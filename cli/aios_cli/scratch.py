"""Shared scratch workspace management and OSC 8 file link helpers."""

from __future__ import annotations

import re
import shutil
import unicodedata
from datetime import datetime
from pathlib import Path

from rich.markup import escape


def file_link_markup(path: Path, label: str | None = None) -> str:
    """Return Rich OSC 8 `[link=file:///...]` markup with escaped label text."""
    resolved = Path(path).resolve()
    raw_label = str(path) if label is None else label
    return f"[link={resolved.as_uri()}]{escape(raw_label)}[/link]"


class ScratchManager:
    """Manage `scratch/` run directories and persistent `notes.md` lazily."""

    def __init__(self, root: Path) -> None:
        self.root: Path = Path(root).resolve()
        self.notes_path: Path = self.root / "notes.md"

    def is_inside_scratch(self, path: Path) -> bool:
        """Return True iff `path` resolves strictly inside `self.root`."""
        return Path(path).resolve().is_relative_to(self.root)

    @staticmethod
    def slugify(text: str, max_len: int = 32) -> str:
        """Fold Unicode text to an ASCII `[a-z0-9_]` slug capped at `max_len`."""
        normalized = unicodedata.normalize("NFKD", text)
        ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
        tokens = re.findall(r"[a-z0-9]+", ascii_text)
        slug = "_".join(tokens)
        if max_len > 0:
            slug = slug[:max_len].rstrip("_")
        else:
            slug = ""
        return slug or "task"

    def create_run_dir(self, task_name: str) -> Path:
        """Create and return a timestamped run directory under `self.root`."""
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}_{self.slugify(task_name)}"
        idx = 1
        while True:
            suffix = "" if idx == 1 else f"_{idx}"
            candidate = self.root / f"{base}{suffix}"
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            except FileExistsError:
                idx += 1

    def list_runs(self) -> list[Path]:
        """Return existing run subdirectories in `self.root` sorted newest first."""
        if not self.root.is_dir():
            return []
        runs = [entry for entry in self.root.iterdir() if entry.is_dir()]
        return sorted(runs, key=lambda p: p.name, reverse=True)

    def clean(self, keep_notes: bool = True) -> int:
        """Remove run directories and files in `self.root`; return removed entry count."""
        if not self.root.exists():
            return 0
        removed = 0
        for entry in list(self.root.iterdir()):
            if keep_notes and entry == self.notes_path:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
            removed += 1
        return removed

    def read_notes(self) -> str:
        """Return contents of `notes.md`, or empty string if absent."""
        if not self.notes_path.is_file():
            return ""
        return self.notes_path.read_text(encoding="utf-8")

    def append_note(self, text: str) -> Path:
        """Append a timestamped entry to `notes.md` and return its path."""
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"- [{stamp}] {text.strip()}\n"
        with self.notes_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(entry)
        return self.notes_path

    def clear_notes(self) -> None:
        """Delete `notes.md` if it exists."""
        if self.notes_path.exists():
            self.notes_path.unlink()
