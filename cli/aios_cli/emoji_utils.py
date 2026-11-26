"""Emoji shortcode expansion and lookup helpers."""

from __future__ import annotations

import re

EMOJI_MAP: dict[str, str] = {
    "100": "💯",
    "ai": "🤖",
    "alert": "🚨",
    "art": "🎨",
    "battery": "🔋",
    "bell": "🔔",
    "bolt": "⚡",
    "book": "📖",
    "boom": "💥",
    "brain": "🧠",
    "bug": "🐛",
    "bulb": "💡",
    "chart": "📈",
    "check": "✅",
    "chip": "💾",
    "clap": "👏",
    "clock": "⏱️",
    "cloud": "☁️",
    "code": "💻",
    "coffee": "☕",
    "cog": "⚙️",
    "compass": "🧭",
    "cpu": "🖥️",
    "crab": "🦀",
    "cross": "❌",
    "crown": "👑",
    "cz": "🇨🇿",
    "dart": "🎯",
    "dice": "🎲",
    "doc": "📄",
    "earth": "🌍",
    "eyes": "👀",
    "file": "📁",
    "fire": "🔥",
    "flag": "🚩",
    "floppy": "💾",
    "folder": "📂",
    "gear": "⚙️",
    "gem": "💎",
    "ghost": "👻",
    "gift": "🎁",
    "globe": "🌐",
    "green": "🟢",
    "hammer": "🔨",
    "heart": "❤️",
    "hourglass": "⏳",
    "info": "ℹ️",
    "joy": "😂",
    "key": "🔑",
    "laptop": "💻",
    "laugh": "😄",
    "leaf": "🍃",
    "lightning": "⚡",
    "link": "🔗",
    "lock": "🔒",
    "mag": "🔍",
    "mail": "✉️",
    "memo": "📝",
    "microscope": "🔬",
    "money": "💰",
    "moon": "🌙",
    "muscle": "💪",
    "music": "🎵",
    "nerd": "🤓",
    "new": "🆕",
    "ok": "👌",
    "package": "📦",
    "paperclip": "📎",
    "party": "🥳",
    "pencil": "✏️",
    "penguin": "🐧",
    "pin": "📌",
    "plug": "🔌",
    "plus1": "👍",
    "poop": "💩",
    "pray": "🙏",
    "question": "❓",
    "rainbow": "🌈",
    "red": "🔴",
    "robot": "🤖",
    "rocket": "🚀",
    "satellite": "📡",
    "save": "💾",
    "search": "🔎",
    "shield": "🛡️",
    "sleep": "😴",
    "smile": "😊",
    "snake": "🐍",
    "sparkles": "✨",
    "star": "⭐",
    "stop": "🛑",
    "sun": "☀️",
    "tada": "🎉",
    "target": "🎯",
    "terminal": "🖥️",
    "think": "💭",
    "thinking": "🤔",
    "thumbsdown": "👎",
    "thumbsup": "👍",
    "tools": "🛠️",
    "trash": "🗑️",
    "trophy": "🏆",
    "unlock": "🔓",
    "up": "⬆️",
    "warn": "⚠️",
    "warning": "⚠️",
    "wave": "👋",
    "wrench": "🔧",
    "x": "❌",
    "yellow": "🟡",
    "zap": "⚡",
}

_SHORTCODE_RE = re.compile(r":([a-z0-9_+-]+):")


def expand_shortcodes(text: str) -> str:
    """Replace known `:shortcode:` tokens with Unicode emojis.

    Unknown `:tokens:`, URLs (`https://...`), C++ scopes (`std::vector`),
    and timestamps (`23:45:00`) are left completely untouched.
    """
    if ":" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        code = match.group(1)
        return EMOJI_MAP.get(code, match.group(0))

    return _SHORTCODE_RE.sub(_replace, text)


def search_emojis(query: str = "") -> list[tuple[str, str]]:
    """Return `(shortcode, emoji)` pairs matching `query` case-insensitively."""
    q = query.strip().lower().strip(":")
    items = sorted(EMOJI_MAP.items(), key=lambda kv: kv[0])
    if not q:
        return items
    return [(code, emoji) for code, emoji in items if q in code]
