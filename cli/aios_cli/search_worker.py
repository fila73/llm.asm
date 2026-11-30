"""Isolated worker for `search_text`: walks, reads and regex-matches in a child process.

Invoked as `python -m aios_cli.search_worker <args.json>`; prints one JSON object.
Running in a child lets the parent enforce a hard timeout even against catastrophic
regex backtracking, which cannot be interrupted in-process.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path


def _is_reparse(path: Path) -> bool:
    """True for symlinks and NTFS junctions."""
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if is_junction is not None and is_junction():
            return True
        attrs = getattr(os.lstat(path), "st_file_attributes", 0)
        # FILE_ATTRIBUTE_REPARSE_POINT on a directory entry that is not a plain file
        return bool(attrs & 0x400) and path.is_dir()
    except OSError:
        return True


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return False


def _read_capped(path: Path, cap: int) -> tuple[str, bool]:
    with path.open("rb") as fh:
        data = fh.read(cap + 1)
    capped = len(data) > cap
    return data[:cap].decode("utf-8", errors="replace"), capped


def run(cfg: dict) -> dict:
    target = Path(cfg["target"])
    pattern: str = cfg["pattern"]
    max_files: int = int(cfg["max_files"])
    max_file_bytes: int = int(cfg["max_file_bytes"])
    max_preview: int = int(cfg["max_preview"])
    seconds: float = float(cfg["seconds"])
    skip_dirs = set(cfg.get("skip_dirs", []))

    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)

    started = time.monotonic()
    stopped_early = ""
    is_single = False
    files: list[Path] = []

    if target.is_file():
        is_single = True
        root = target.parent.resolve()
        if _is_reparse(target) or not _inside(target, root):
            return {"status": "refused"}
        files = [target]
    elif target.is_dir():
        root = target.resolve()
        if _is_reparse(target) and not target.samefile(root):
            return {"status": "refused"}
        for cur, dirs, names in os.walk(root, followlinks=False):
            cur_p = Path(cur)
            dirs[:] = sorted(
                d for d in dirs
                if d not in skip_dirs and not _is_reparse(cur_p / d) and _inside(cur_p / d, root)
            )
            for name in sorted(names, key=str.lower):
                if len(files) >= max_files:
                    stopped_early = f"limit {max_files} souborů"
                    break
                if time.monotonic() - started > seconds:
                    stopped_early = f"časový limit {seconds:g}s"
                    break
                entry = cur_p / name
                try:
                    if _is_reparse(entry) or not entry.is_file() or not _inside(entry, root):
                        continue
                    if entry.stat().st_size > max_file_bytes:
                        continue
                except OSError:
                    continue
                files.append(entry)
            if stopped_early:
                break
    else:
        return {"status": "notfound"}

    total = lines_n = files_n = 0
    previews: list[str] = []
    for file_path in files:
        if time.monotonic() - started > seconds:
            stopped_early = stopped_early or f"časový limit {seconds:g}s"
            break
        try:
            content, capped = _read_capped(file_path, max_file_bytes)
        except OSError:
            continue
        if capped:
            stopped_early = stopped_early or f"soubor zkrácen na {max_file_bytes} B"
        label = file_path.name if is_single else file_path.relative_to(root).as_posix()
        file_matched = False
        for line_no, line in enumerate(content.splitlines(), start=1):
            count = len(rx.findall(line))
            if count > 0:
                total += count
                lines_n += 1
                file_matched = True
                if len(previews) < max_preview:
                    shown = line[:1000]
                    previews.append(
                        f"{line_no}: {shown}" if is_single else f"{label}: {line_no}: {shown}"
                    )
        if file_matched:
            files_n += 1

    return {
        "status": "ok",
        "total": total,
        "lines": lines_n,
        "files": files_n,
        "previews": previews,
        "stopped_early": stopped_early,
    }


def main(argv: list[str]) -> int:
    with open(argv[1], "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    result = run(cfg)
    sys.stdout.write(json.dumps(result, ensure_ascii=True))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
