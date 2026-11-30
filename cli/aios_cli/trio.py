"""Deterministic `/trio <task>` pipeline: spec (254) -> code (253) -> pytest -> review (254)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .markdown_view import split_think_and_answer
from .scratch import file_link_markup
from .tools import truncate_utf8
from .transport import SERIAL_MAX_BYTES

if TYPE_CHECKING:  # pragma: no cover
    from .app import AiosReplApp

# Single place that bounds every prompt the pipeline sends to a peer VM.
# Derived from the serial line limit; the headroom covers wrappers added by `query_peer_vm`.
SERIAL_LINE_BYTES = SERIAL_MAX_BYTES
TRIO_PROMPT_BYTES = SERIAL_LINE_BYTES - 1024
TRIO_TASK_ECHO_BYTES = 2000  # task text repeated inside the coder prompt

SPEC_VMID = 254
CODER_VMID = 253
MAX_PYTEST_FIX_ITERATIONS = 2
MAX_REVIEW_FIX_PASSES = 1
CODER_TOOL_STEPS = 3

SOLUTION_NAME = "solution.py"
TEST_NAME = "test_solution.py"

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)([^\n`]*)\r?\n(.*?)(?:```|\Z)", re.DOTALL)
_FILE_LABEL_RE = re.compile(r"(?<![\w])(test_solution|solution)\.py")
_VERDICT_RE = re.compile(r"^[\s>#-]*verdi(?:ct|kt)\s*[:=-]\s*(critical|ok)\b", re.IGNORECASE | re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"[*_`]")


def _extract_blocks(text: str) -> dict[str, tuple[str, bool]]:
    """Map `solution.py` / `test_solution.py` to `(code, explicitly_labelled)` from fenced blocks."""
    files: dict[str, tuple[str, bool]] = {}
    prev_end = 0
    for match in _FENCE_RE.finditer(text):
        lang = match.group(1).lower()
        info = match.group(2)
        code = match.group(3).rstrip("\n") + "\n"
        preceding = text[prev_end : match.start()][-200:]
        prev_end = match.end()
        if lang not in {"", "python", "py", "python3"}:
            continue
        if not code.strip():
            continue

        first_line = code.lstrip().splitlines()[0] if code.strip() else ""
        label = _FILE_LABEL_RE.search(info)
        if label is None and first_line.lstrip().startswith("#"):
            label = _FILE_LABEL_RE.search(first_line)
        if label is None:
            labels = list(_FILE_LABEL_RE.finditer(preceding))
            label = labels[-1] if labels else None
        if label is not None:
            name, labelled = f"{label.group(1)}.py", True
        elif "def test_" in code:
            name, labelled = TEST_NAME, False
        else:
            name, labelled = SOLUTION_NAME, False
        # First block per name wins, except that an explicitly labelled block beats an unlabelled one.
        if name not in files or (labelled and not files[name][1]):
            files[name] = (code, labelled)
    return files


def extract_python_files_from_response(text: str) -> dict[str, str]:
    """Extract `solution.py` / `test_solution.py` from fenced (optionally labeled) code blocks."""
    return {name: code for name, (code, _) in _extract_blocks(text).items()}


def _top_level_names(source: str) -> set[str] | None:
    """Top-level function/class names of `source`, or None when it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _fallback_may_write(existing: str | None, code: str, labelled: bool) -> bool:
    """Decide whether a code-block fallback may write `code` over `existing` (None = file absent)."""
    new_names = _top_level_names(code)
    if new_names is None:
        return False  # never write what does not parse
    if existing is None or labelled:
        return True
    old_names = _top_level_names(existing) or set()
    return old_names <= new_names


def parse_review_verdict(review_text: str) -> str:
    """Return `critical`, `ok` or `unknown` from the LAST explicit `VERDICT:`/`VERDIKT:` line."""
    verdicts = _VERDICT_RE.findall(_MD_EMPHASIS_RE.sub("", review_text))
    return verdicts[-1].lower() if verdicts else "unknown"


def review_has_critical_issues(review_text: str) -> bool:
    """Return True only when the review's explicit verdict is CRITICAL."""
    return parse_review_verdict(review_text) == "critical"


def _tail_bytes(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[-max_bytes:].decode("utf-8", errors="ignore")


def _fit_prompt(head: str, body: str, budget: int, *, keep_end: bool = False, tail: str = "") -> str:
    """Compose `head + body + tail`, shrinking only `body` so the whole fits `budget` bytes."""
    room = max(0, budget - len(head.encode("utf-8")) - len(tail.encode("utf-8")))
    if keep_end:
        body_fit = _tail_bytes(body, room)
    else:
        body_fit, _ = truncate_utf8(body, room)
    return head + body_fit + tail


@dataclass
class TrioRunResult:
    """Outcome of one `/trio` run."""

    task: str
    run_dir: Path
    spec_path: Path
    solution_path: Path
    test_path: Path
    review_path: Path
    passed: bool = False
    pytest_output: str = ""
    pytest_fix_iterations: int = 0
    review_critical: bool = False
    review_verdict: str = "unknown"  # critical | ok | unknown | not_performed
    review_fix_applied: bool = False
    review_fix_kept: bool = False  # fix passed pytest (not re-reviewed); False = discarded
    errors: list[str] = field(default_factory=list)


class TrioPipeline:
    """Orchestrate VM 254 (spec/review), VM 253 (coder) and local pytest in `scratch/<run>/`."""

    def __init__(self, app: "AiosReplApp", prompt_budget: int = TRIO_PROMPT_BYTES) -> None:
        self.app = app
        self.prompt_budget = min(prompt_budget, SERIAL_LINE_BYTES)

    # -- helpers -----------------------------------------------------------------
    def _reset_peer(self, vmid: int) -> None:
        peer = self.app._clone_transport_for_vm(vmid)
        try:
            peer.send_line("/clear")
        except Exception as exc:
            self.app.console.print(f"[yellow]Pozn.: /clear na VM {vmid} selhalo ({exc}).[/yellow]")
        self.app._ensure_system_prompt_synced(transport=peer, force=True, warn_on_error=True)

    def _ask_text(self, vmid: int, prompt: str) -> str:
        res = self.app.query_peer_vm(vmid, prompt, stream_to_console=False)
        _, answer, _ = split_think_and_answer(res.answer)
        return (answer or res.answer).strip()

    def _snapshot(self, *paths: Path) -> list[str | None]:
        return [p.read_text(encoding="utf-8") if p.is_file() else None for p in paths]

    def _ask_coder(
        self, prompt: str, run_dir: Path, solution: Path, test: Path, *, protect_test: bool = False
    ) -> None:
        """Send a prompt to 253 with the bounded scratch tool loop; fall back to fenced blocks."""
        before = self._snapshot(solution, test)
        res = self.app.query_peer_vm(
            CODER_VMID,
            prompt,
            stream_to_console=False,
            allow_peer_tools=True,
            max_peer_tool_steps=CODER_TOOL_STEPS,
        )
        after = self._snapshot(solution, test)
        extracted = _extract_blocks(res.answer)
        for path, old, new in zip((solution, test), before, after):
            if new is not None and new != old:
                continue  # the tool loop already produced/changed this file
            found = extracted.get(path.name)
            if not found:
                continue
            code, labelled = found
            if protect_test and path == test and not labelled:
                continue  # a fix pass targets solution.py; never clobber tests via unlabelled blocks
            if _fallback_may_write(new, code, labelled):
                path.write_text(code, encoding="utf-8", newline="\n")
                self.app.console.print(f"[dim]📄 {file_link_markup(path)} (záloha z bloku kódu)[/dim]")

    def _run_pytest(self, run_dir: Path) -> tuple[bool, str]:
        res = self.app.tool_executor.run_pytest(str(run_dir))
        return res.ok, res.output

    @staticmethod
    def _last_line(text: str) -> str:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return lines[-1] if lines else ""

    def _rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.app.cwd).as_posix()
        except ValueError:
            return str(path)

    def _step(self, n: int, text: str) -> None:
        self.app.console.print(f"[bold magenta]Trio krok {n}/5 · {text}[/bold magenta]")

    # -- pipeline ----------------------------------------------------------------
    def run(self, task: str) -> TrioRunResult:
        app = self.app
        budget = self.prompt_budget
        task = task.strip()
        run_dir = app.scratch.create_run_dir(task)
        rel = self._rel(run_dir)
        result = TrioRunResult(
            task=task,
            run_dir=run_dir,
            spec_path=run_dir / "spec.md",
            solution_path=run_dir / SOLUTION_NAME,
            test_path=run_dir / TEST_NAME,
            review_path=run_dir / "review.md",
        )
        app.console.print(f"[bold]🎬 Trio běh: {file_link_markup(run_dir, rel)}[/bold]")
        self._reset_peer(SPEC_VMID)
        self._reset_peer(CODER_VMID)

        # Step 1: spec by 254
        self._step(1, "specifikace (254)")
        spec_prompt = _fit_prompt(
            "Napiš stručný spec.md (max 12 řádků): účel, signatury funkcí, okrajové případy. Úkol: ",
            task,
            budget,
        )
        spec = self._ask_text(SPEC_VMID, spec_prompt)
        if not spec:
            app.console.print("[yellow]VM 254 vrátila prázdný spec, zkouším znovu.[/yellow]")
            spec = self._ask_text(SPEC_VMID, spec_prompt)
        if not spec:
            result.errors.append("VM 254 dvakrát vrátila prázdný spec, běh přerušen")
            self._finish(result)
            return result
        result.spec_path.write_text(spec + "\n", encoding="utf-8", newline="\n")

        # Step 2: code + tests by 253
        self._step(2, "kód a testy (253)")
        code_head = (
            f"Task: {truncate_utf8(task, TRIO_TASK_ECHO_BYTES)[0]} | Spec: "
        )
        code_tail = (
            f" | write_file {rel}/{SOLUTION_NAME} and {rel}/{TEST_NAME} "
            "(test does `from solution import ...`). Do not run pytest."
        )
        code_prompt = _fit_prompt(code_head, spec, budget, tail=code_tail)
        self._ask_coder(code_prompt, run_dir, result.solution_path, result.test_path)
        for path in (result.solution_path, result.test_path):
            if not path.is_file():
                result.errors.append(f"Chybí soubor {path.name}")
        if result.errors:
            self._finish(result)
            return result

        # Step 3: local pytest + max 2 fix iterations
        self._step(3, "pytest lokálně (0 tokenů)")
        result.passed, result.pytest_output = self._run_pytest(run_dir)
        while not result.passed and result.pytest_fix_iterations < MAX_PYTEST_FIX_ITERATIONS:
            result.pytest_fix_iterations += 1
            app.console.print(
                f"[yellow]pytest selhal, oprava {result.pytest_fix_iterations}/{MAX_PYTEST_FIX_ITERATIONS}[/yellow]"
            )
            fix_head = f"pytest FAILED in {rel}. Fix {SOLUTION_NAME} (read_file/write_file). Output tail: "
            fix_prompt = _fit_prompt(fix_head, result.pytest_output, budget, keep_end=True)
            self._ask_coder(fix_prompt, run_dir, result.solution_path, result.test_path, protect_test=True)
            result.passed, result.pytest_output = self._run_pytest(run_dir)

        # Step 4: review by 254 (+ max 1 fix pass if critical)
        self._step(4, "review (254)")
        review = self._review(result)
        if review:
            result.review_verdict = parse_review_verdict(review)
        else:
            result.review_verdict = "not_performed"
            review = "Review neproběhlo: VM 254 dvakrát vrátila prázdnou odpověď."
        result.review_path.write_text(review + "\n", encoding="utf-8", newline="\n")
        result.review_critical = result.review_verdict == "critical"
        fix_passes = 0
        while result.review_critical and fix_passes < MAX_REVIEW_FIX_PASSES:
            fix_passes += 1
            result.review_fix_applied = True
            app.console.print("[yellow]Review našlo kritické chyby, jedna oprava na 253[/yellow]")
            snapshot = self._snapshot(result.solution_path, result.test_path)
            fix_head = f"Reviewer found critical bugs in {rel}/{SOLUTION_NAME}. Fix via write_file. Review: "
            fix_prompt = _fit_prompt(fix_head, review, budget)
            self._ask_coder(fix_prompt, run_dir, result.solution_path, result.test_path, protect_test=True)
            result.passed, result.pytest_output = self._run_pytest(run_dir)
            if result.passed:
                result.review_fix_kept = True
            else:
                for path, content in zip((result.solution_path, result.test_path), snapshot):
                    if content is not None:
                        path.write_text(content, encoding="utf-8", newline="\n")
                app.console.print("[yellow]Oprava po review rozbila testy, vracím původní soubory.[/yellow]")
                result.passed, result.pytest_output = self._run_pytest(run_dir)

        self._finish(result)
        return result

    def _review(self, result: TrioRunResult) -> str:
        sol = result.solution_path.read_text(encoding="utf-8")
        tst = result.test_path.read_text(encoding="utf-8")
        status = "PASSED" if result.passed else "FAILED"
        head = (
            "Critical code review. Give your reasoning and the bugs first; the LAST line of your reply "
            "must be exactly 'VERDICT: OK' or 'VERDICT: CRITICAL'. "
        )
        summary = f"pytest {status}: {self._last_line(result.pytest_output)[:100]} "
        room = max(0, self.prompt_budget - len((head + summary).encode("utf-8")) - 40)
        sol_len = len(sol.encode("utf-8"))
        tst_len = len(tst.encode("utf-8"))
        # Typical case: both files fit whole; otherwise solution gets up to 55% of the room.
        sol_budget = sol_len if sol_len + tst_len <= room else int(room * 0.55)
        sol_fit, _ = truncate_utf8(sol, sol_budget)
        tst_fit, _ = truncate_utf8(tst, room - len(sol_fit.encode("utf-8")))
        prompt = f"{head}{summary}[solution.py] {sol_fit} [test_solution.py] {tst_fit}"
        reply = self._ask_text(SPEC_VMID, prompt)
        if not reply:
            self.app.console.print("[yellow]VM 254 vrátila prázdný review, zkouším znovu.[/yellow]")
            reply = self._ask_text(SPEC_VMID, prompt)
        return reply  # empty string = review not performed

    def _finish(self, result: TrioRunResult) -> None:
        """Step 5: concise Czech summary with clickable links."""
        self._step(5, "shrnutí")
        con = self.app.console
        if result.errors:
            con.print(f"[red]✗ Trio selhalo: {'; '.join(result.errors)}[/red]")
        elif result.passed:
            con.print("[green]✓ pytest prošel[/green]")
        else:
            con.print("[red]✗ pytest stále selhává[/red]")
        if result.pytest_output:
            con.print(f"[dim]pytest: {self._last_line(result.pytest_output)}[/dim]")
        if result.pytest_fix_iterations:
            con.print(f"Opravy kódu po pytestu: {result.pytest_fix_iterations}")
        if result.review_path.is_file():
            if result.review_verdict == "not_performed":
                con.print("Review: review neproběhlo (VM 254 vrátila prázdnou odpověď)")
            elif result.review_verdict == "unknown":
                con.print("Review: verdikt nerozpoznán (bez opravy)")
            elif not result.review_critical:
                con.print("Review: bez kritických chyb")
            elif result.review_fix_kept:
                con.print(
                    "Review: kritické chyby, oprava prošla testy, ale nebyla znovu zkontrolována reviewem"
                )
            else:
                con.print(
                    "Review: kritické chyby, oprava zahozena (rozbila testy), kritické chyby zůstávají otevřené"
                )
        for path in (result.spec_path, result.solution_path, result.test_path, result.review_path):
            if path.is_file():
                con.print(f"📄 {file_link_markup(path, path.name)}")
