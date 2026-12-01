"""Deterministic `/trio <task>` pipeline: spec (254) -> code (253) -> pytest -> review (254)."""

from __future__ import annotations

import ast
import re
import shutil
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

_PY_LANGS = {"", "python", "py", "python3"}
_FENCE_RE = re.compile(r"```([^\n`]*)\r?\n(.*?)(?:```|\Z)", re.DOTALL)
_FILE_LABEL_RE = re.compile(r"(?<![\w])(test_solution|solution)\.py")
_BARE_NAME_RE = re.compile(r"(test_solution|solution)\.py")
_FIRST_LINE_LABEL_RE = re.compile(r"\s*#\s*(?:[\w.\-/\\]*[/\\])?(test_solution|solution)\.py\s*")
# A column-0 comment that is exactly a (possibly path-prefixed) filename: starts a new file inside
# one fenced block ("# scratch/<run>/solution.py ... # scratch/<run>/test_solution.py ...").
_FILE_MARKER_LINE_RE = re.compile(
    r"^#[ \t]*(?:[\w.\-/\\]*[/\\])?(?:test_solution|solution)\.py[ \t]*\r?$", re.MULTILINE
)
_HAS_TEST_RE = re.compile(r"\bdef\s+test_")
_VERDICT_RE = re.compile(
    r"^[\s>#-]*(?:\d+[.)]\s*)?verdi(?:ct|kt)\s*[:=-]\s*(?P<rest>.*)$", re.IGNORECASE | re.MULTILINE
)
_VERDICT_WORD_RE = re.compile(r"(critical|ok)\b", re.IGNORECASE)
_BOTH_WORDS_RES = (re.compile(r"\bcritical\b", re.IGNORECASE), re.compile(r"\bok\b", re.IGNORECASE))
# Both options offered side by side ("OK or CRITICAL", "OK/CRITICAL", "OK or VERDICT: CRITICAL"):
# an echoed prompt template, not a decision.
_VERDICT_ECHO_RE = re.compile(
    r"\b(?:ok|critical)\b\W*(?:(?:or|nebo)\b\W*)?(?:verdi(?:ct|kt)\b\W*)?\b(?:ok|critical)\b",
    re.IGNORECASE,
)
MIN_TEST_FUNCTIONS = 4  # asked of the coder in step 2 (a request, not enforced)
_MD_EMPHASIS_RE = re.compile(r"[*_`]")
_PIPELINE_FILES = {"spec.md", SOLUTION_NAME, TEST_NAME, "review.md"}


def _safe_parse(source: str) -> ast.Module | None:
    """`ast.parse` for untrusted text; None when it does not parse (including hostile nesting)."""
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _extract_blocks(text: str) -> dict[str, tuple[str, bool]]:
    """Map `solution.py` / `test_solution.py` to `(code, explicitly_labelled)` from fenced blocks.

    Labelled = filename in the fence info string (also a bare ```solution.py fence) or a first-line
    comment that is exactly the filename. A filename in the prose before the fence is only a hint.
    """
    files: dict[str, tuple[str, bool]] = {}
    prev_end = 0
    segments: list[tuple[list[str], str, str]] = []
    for match in _FENCE_RE.finditer(text):
        tokens = match.group(1).split()
        body = match.group(2)
        preceding = text[prev_end : match.start()][-200:]
        prev_end = match.end()
        first = tokens[0] if tokens else ""
        if first.lower() not in _PY_LANGS and not _BARE_NAME_RE.fullmatch(first):
            continue
        # One block holding both files: split at each filename comment line. The part before the
        # first marker keeps the fence's own label; the marked parts are labelled by their marker.
        cuts = [m.start() for m in _FILE_MARKER_LINE_RE.finditer(body)]
        if not cuts or body[: cuts[0]].strip():
            segments.append((tokens, body[: cuts[0]] if cuts else body, preceding))
        for start, end in zip(cuts, cuts[1:] + [len(body)]):
            segments.append((["python"], body[start:end], ""))

    for tokens, body, preceding in segments:
        code = body.rstrip("\n") + "\n"
        first = tokens[0] if tokens else ""
        bare = _BARE_NAME_RE.fullmatch(first)
        if not code.strip():
            continue

        has_tests = bool(_HAS_TEST_RE.search(code))
        explicit = bare or _FILE_LABEL_RE.search(" ".join(tokens[1:]))
        if explicit is None:
            explicit = _FIRST_LINE_LABEL_RE.fullmatch(code.lstrip().splitlines()[0])
        if explicit is not None:
            name, labelled = f"{explicit.group(1)}.py", True
            if (name == TEST_NAME) != has_tests:
                continue  # tests never go to solution.py; test_solution.py never gets test-less code
        else:
            labelled = False
            hints = list(_FILE_LABEL_RE.finditer(preceding))
            hint = f"{hints[-1].group(1)}.py" if hints else None
            if hint is not None and (hint == TEST_NAME) == has_tests:
                name = hint
            else:
                name = TEST_NAME if has_tests else SOLUTION_NAME
        # First block per name wins; a labelled block beats an unlabelled one, but only if it parses,
        # and a parseable block replaces an unparseable one.
        old = files.get(name)
        valid = _safe_parse(code) is not None
        if old is None:
            files[name] = (code, labelled)
        elif valid and (_safe_parse(old[0]) is None or (labelled and not old[1])):
            files[name] = (code, labelled)
    return files


def extract_python_files_from_response(text: str) -> dict[str, str]:
    """Extract `solution.py` / `test_solution.py` from fenced (optionally labeled) code blocks."""
    return {name: code for name, (code, _) in _extract_blocks(text).items()}


def _top_level_names(source: str) -> set[str] | None:
    """Top-level function/class names of `source`, or None when it does not parse."""
    tree = _safe_parse(source)
    if tree is None:
        return None
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _test_function_names(source: str) -> set[str] | None:
    """Top-level `test_*` function names of `source`, or None when it does not parse."""
    tree = _safe_parse(source)
    if tree is None:
        return None
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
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
    """Return `critical`, `ok` or `unknown` from the LAST unambiguous `VERDICT:`/`VERDIKT:` line.

    A line offering both words as alternatives ("OK or CRITICAL", an echoed prompt template) is not
    a verdict and is skipped. A line that merely mentions the other word after its verdict
    ("OK, no critical issues") counts by its first word.
    """
    for m in reversed(list(_VERDICT_RE.finditer(_MD_EMPHASIS_RE.sub("", review_text)))):
        rest = m.group("rest")
        if all(r.search(rest) for r in _BOTH_WORDS_RES) and _VERDICT_ECHO_RE.search(rest):
            continue
        word = _VERDICT_WORD_RE.match(rest.strip())
        if word:
            return word.group(1).lower()
    return "unknown"


def parse_followup_verdict(reply: str) -> str:
    """Verdict from the answer to a follow-up question: a `VERDICT:` line, else a bare single word.

    A reply naming both words without a verdict line stays `unknown`.
    """
    verdict = parse_review_verdict(reply)
    if verdict != "unknown":
        return verdict
    plain = _MD_EMPHASIS_RE.sub("", reply)
    has_critical, has_ok = (bool(r.search(plain)) for r in _BOTH_WORDS_RES)
    if has_critical == has_ok:
        return "unknown"
    word = _VERDICT_WORD_RE.match(plain.strip())
    return word.group(1).lower() if word else "unknown"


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
    review_first_verdict: str = "unknown"  # verdict of the review itself, before any follow-up
    review_followup_asked: bool = False  # 254 was asked a second time about its verdict
    review_fix_applied: bool = False
    review_fix_kept: bool = False  # fix passed pytest (not re-reviewed); False = discarded
    review_fix_baseline_passed: bool = False  # pytest state right before the review fix pass
    tests_modified: bool = False  # test_solution.py changed (kept) during a fix pass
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

    def _clean_run_dir(self, run_dir: Path) -> None:
        """Delete everything in the run dir that is not one of the pipeline's own artefacts."""
        removed: list[str] = []
        for entry in sorted(run_dir.iterdir()):
            if entry.name in _PIPELINE_FILES:
                continue
            is_dir = entry.is_dir() and not entry.is_symlink()
            try:
                if is_dir:
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            except OSError:
                continue
            if entry.name not in {"__pycache__", ".pytest_cache"}:
                removed.append(entry.name + ("/" if is_dir else ""))
        if removed:
            self.app.console.print(f"[dim]Odstraněno z běhu (cizí soubory): {', '.join(removed)}[/dim]")

    def _restore_files(self, run_dir: Path, paths: tuple[Path, ...], contents: list[str | None]) -> None:
        for path, content in zip(paths, contents):
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(content, encoding="utf-8", newline="\n")
        self._clean_run_dir(run_dir)

    def _ask_coder(
        self, prompt: str, run_dir: Path, solution: Path, test: Path, *, protect_test: bool = False
    ) -> bool:
        """Send a prompt to 253 with the bounded scratch tool loop; fall back to fenced blocks.

        Always removes foreign files afterwards. In a fix pass (`protect_test`) a changed test file is
        kept only if it parses and keeps every old top-level `test_*` function. Returns True when a
        test-file change was kept.
        """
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
        self._clean_run_dir(run_dir)
        if not protect_test:
            return False
        old_test, new_test = before[1], self._snapshot(test)[0]
        if new_test == old_test:
            return False
        old_names = _test_function_names(old_test) if old_test is not None else set()
        new_names = _test_function_names(new_test) if new_test is not None else None
        if new_names is not None and old_names is not None and old_names <= new_names:
            return True
        self._restore_files(run_dir, (test,), [old_test])
        self.app.console.print(
            "[yellow]Oprava měnila testy (ubraly se testy nebo nejsou platné), vracím původní test.[/yellow]"
        )
        return False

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
            f"(test does `from solution import ...`; at least {MIN_TEST_FUNCTIONS} separate test_ functions, "
            "one per edge case of the spec). Do not run pytest."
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
            if self._ask_coder(fix_prompt, run_dir, result.solution_path, result.test_path, protect_test=True):
                result.tests_modified = True
            result.passed, result.pytest_output = self._run_pytest(run_dir)

        # Step 4: review by 254 (+ max 1 fix pass if critical)
        self._step(4, "review (254)")
        review = self._review(result)
        if review:
            result.review_verdict = result.review_first_verdict = parse_review_verdict(review)
            review = self._confirm_verdict(result, review)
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
            files = (result.solution_path, result.test_path)
            snapshot = self._snapshot(*files)
            result.review_fix_baseline_passed = result.passed
            fix_head = f"Reviewer found critical bugs in {rel}/{SOLUTION_NAME}. Fix via write_file. Review: "
            fix_prompt = _fit_prompt(fix_head, review, budget)
            test_changed = self._ask_coder(
                fix_prompt, run_dir, result.solution_path, result.test_path, protect_test=True
            )
            result.passed, result.pytest_output = self._run_pytest(run_dir)
            if result.passed:
                result.review_fix_kept = True
                result.tests_modified = result.tests_modified or test_changed
            else:
                self._restore_files(run_dir, files, snapshot)
                if result.review_fix_baseline_passed:
                    app.console.print("[yellow]Oprava po review rozbila testy, vracím původní soubory.[/yellow]")
                else:
                    app.console.print(
                        "[yellow]Oprava po review nepomohla (testy stále selhávají), vracím původní soubory.[/yellow]"
                    )
                result.passed, result.pytest_output = self._run_pytest(run_dir)

        self._finish(result)
        return result

    def _review(self, result: TrioRunResult) -> str:
        sol = result.solution_path.read_text(encoding="utf-8")
        tst = result.test_path.read_text(encoding="utf-8")
        status = "PASSED" if result.passed else "FAILED"
        head = (
            "Critical code review. Give your reasoning and the bugs first; the LAST line of your reply "
            "must be the word VERDICT, a colon, then a single word: OK when there are no critical defects, "
            "CRITICAL otherwise. "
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

    def _confirm_verdict(self, result: TrioRunResult, review: str) -> str:
        """Ask 254 once more when its verdict is missing, or CRITICAL although pytest passes.

        Same conversation, so the question is short. An unreadable answer changes nothing; a CRITICAL
        is only ever taken back by an explicit OK. Returns the review text with the follow-up appended.
        """
        first = result.review_verdict
        if first == "unknown":
            question = (
                "Your review has no clear final verdict. Reply with exactly one word: OK when "
                "solution.py has no critical defect, CRITICAL otherwise."
            )
        elif first == "critical" and result.passed:
            question = (
                "The tests pass. Name one concrete input for which solution.py returns a wrong result or "
                "crashes, with the expected and the actual output. If you cannot name one, the verdict is OK. "
                "The LAST line of your reply must be the word VERDICT, a colon, then a single word."
            )
        else:
            return review
        self.app.console.print(
            "[dim]Doplňující dotaz na verdikt (254): "
            + ("verdikt chybí" if first == "unknown" else "CRITICAL při procházejících testech")
            + "[/dim]"
        )
        result.review_followup_asked = True
        reply = self._ask_text(SPEC_VMID, question)
        if not reply:
            return review
        second = parse_followup_verdict(reply)
        if second != "unknown":
            result.review_verdict = second
        return f"{review}\n\n## Follow-up\n\n{reply}"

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
                con.print("Review: verdikt nerozpoznán ani po doplňujícím dotazu (bez opravy)")
            elif not result.review_critical:
                if result.review_first_verdict == "critical":
                    con.print("Review: bez kritických chyb (254 vzal CRITICAL po doplňujícím dotazu zpět)")
                elif result.review_first_verdict == "unknown":
                    con.print("Review: bez kritických chyb (verdikt až po doplňujícím dotazu)")
                else:
                    con.print("Review: bez kritických chyb")
            elif result.review_fix_kept:
                con.print(
                    "Review: kritické chyby, oprava prošla testy, ale nebyla znovu zkontrolována reviewem"
                )
            elif result.review_fix_baseline_passed:
                con.print(
                    "Review: kritické chyby, oprava zahozena (rozbila testy), kritické chyby zůstávají otevřené"
                )
            else:
                con.print(
                    "Review: kritické chyby, oprava zahozena (nepomohla, testy stále selhávají), "
                    "kritické chyby zůstávají otevřené"
                )
        if result.tests_modified:
            con.print("[yellow]Pozor: testy byly během opravy upraveny (test_solution.py)[/yellow]")
        for path in (result.spec_path, result.solution_path, result.test_path, result.review_path):
            if path.is_file():
                con.print(f"📄 {file_link_markup(path, path.name)}")
