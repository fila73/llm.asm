"""Download, inspect, and install the Obel Mono font and configure Windows Terminal."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from typing import Any
import urllib.request
import zipfile

OBEL_MONO_URL = "https://typographic.systems/download/ObelMono-1.004-ttf.zip"
WT_PROFILE_GUID = "{a105c110-0be1-4f0a-b007-000000000250}"
WT_PROFILE_NAME = "AIOS CLI"
WT_FONT_SIZE = 11


def _default_repo_root() -> Path:
    """Resolve the repository root containing `aios.ps1` dynamically."""
    return Path(__file__).resolve().parents[2]


def _preferred_powershell() -> str:
    """Return `pwsh.exe` if installed, otherwise `powershell.exe`."""
    if shutil.which("pwsh") or shutil.which("pwsh.exe"):
        return "pwsh.exe"
    return "powershell.exe"


def _build_wt_commandline(repo_root: Path) -> str:
    """Build the Windows Terminal profile commandline for `aios.ps1`."""
    launcher = repo_root / "aios.ps1"
    return (
        f'{_preferred_powershell()} -NoLogo -ExecutionPolicy Bypass '
        f'-File "{launcher}"'
    )

FONT_REGISTRY_SUBKEY = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"
HWND_BROADCAST = 0xFFFF
WM_FONTCHANGE = 0x001D
SMTO_ABORTIFHUNG = 0x0002


def _decode_name_record(raw: bytes, platform_id: int) -> str:
    """Decode an OpenType name table string record into clean text."""
    if platform_id in (0, 3):
        text = raw.decode("utf-16-be", errors="replace")
    elif platform_id == 1:
        text = raw.decode("mac_roman", errors="replace")
    else:
        text = raw.decode("latin-1", errors="replace")
    return text.replace("\x00", "").strip()


def parse_ttf_names(ttf_path: Path) -> dict[str, str]:
    """Parse OpenType/TrueType `name` table entries from a `.ttf` file.

    Extracts NameID 16 (Preferred/Typographic Family), NameID 1 (Font Family),
    NameID 2 (Subfamily), and NameID 4 (Full Name), preferring Windows platform
    records (`platformID == 3`, `languageID == 0x0409`).
    """
    data = ttf_path.read_bytes()
    if len(data) < 12:
        raise ValueError(f"Invalid TTF/OTF header in {ttf_path}")

    _, num_tables, _, _, _ = struct.unpack_from(">4sHHHH", data, 0)
    name_offset = None
    name_length = None

    for idx in range(num_tables):
        rec_offset = 12 + idx * 16
        if rec_offset + 16 > len(data):
            break
        tag, _, offset, length = struct.unpack_from(">4sIII", data, rec_offset)
        if tag == b"name":
            name_offset = offset
            name_length = length
            break

    if name_offset is None or name_length is None or name_offset + 6 > len(data):
        raise ValueError(f"Missing `name` table in {ttf_path}")

    _, count, string_offset = struct.unpack_from(">HHH", data, name_offset)
    storage_base = name_offset + string_offset

    # Track best candidate per NameID by priority:
    # (platform == 3 and lang == 0x0409) > (platform == 3) > (platform == 0) > others
    best_by_id: dict[int, tuple[int, str]] = {}
    target_ids = {1, 2, 4, 16}

    for idx in range(count):
        rec_pos = name_offset + 6 + idx * 12
        if rec_pos + 12 > len(data):
            break
        platform_id, _encoding_id, language_id, name_id, length, str_rel_offset = (
            struct.unpack_from(">HHHHHH", data, rec_pos)
        )
        if name_id not in target_ids or length == 0:
            continue

        start = storage_base + str_rel_offset
        end = start + length
        if end > len(data) or end > name_offset + name_length:
            continue

        decoded = _decode_name_record(data[start:end], platform_id)
        if not decoded:
            continue

        if platform_id == 3 and language_id == 0x0409:
            priority = 4
        elif platform_id == 3:
            priority = 3
        elif platform_id == 0:
            priority = 2
        else:
            priority = 1

        prev = best_by_id.get(name_id)
        if prev is None or priority > prev[0]:
            best_by_id[name_id] = (priority, decoded)

    preferred_family = best_by_id.get(16, (0, ""))[1]
    font_family = best_by_id.get(1, (0, ""))[1]
    subfamily = best_by_id.get(2, (0, ""))[1]
    full_name = best_by_id.get(4, (0, ""))[1]

    family_name = preferred_family or font_family or ttf_path.stem
    if not full_name:
        full_name = f"{family_name} {subfamily}".strip() if subfamily else ttf_path.stem

    return {
        "preferred_family": preferred_family,
        "font_family": font_family,
        "family_name": family_name,
        "subfamily": subfamily,
        "full_name": full_name,
    }


def _windows_fonts_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        local_app_data = str(Path.home() / "AppData" / "Local")
    return Path(local_app_data) / "Microsoft" / "Windows" / "Fonts"


def _wt_settings_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        local_app_data = str(Path.home() / "AppData" / "Local")
    return (
        Path(local_app_data)
        / "Packages"
        / "Microsoft.WindowsTerminal_8wekyb3d8bbwe"
        / "LocalState"
        / "settings.json"
    )


def _register_and_notify_windows_font(
    dest_path: Path,
    reg_value_name: str,
) -> str:
    """Register a TrueType font in HKCU and notify GDI."""
    import winreg

    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER,
        FONT_REGISTRY_SUBKEY,
        0,
        winreg.KEY_SET_VALUE,
    ) as key:
        winreg.SetValueEx(key, reg_value_name, 0, winreg.REG_SZ, str(dest_path))

    gdi32 = ctypes.windll.gdi32
    gdi32.AddFontResourceW.argtypes = [ctypes.c_wchar_p]
    gdi32.AddFontResourceW.restype = ctypes.c_int
    gdi32.AddFontResourceW(str(dest_path))
    return reg_value_name


def _broadcast_font_change() -> None:
    """Notify running Windows applications that installed fonts changed."""
    user32 = ctypes.windll.user32
    user32.SendMessageTimeoutW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_size_t,
        ctypes.c_ssize_t,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    user32.SendMessageTimeoutW.restype = ctypes.c_ssize_t
    result = ctypes.c_size_t(0)
    user32.SendMessageTimeoutW(
        ctypes.c_void_p(HWND_BROADCAST),
        WM_FONTCHANGE,
        0,
        0,
        SMTO_ABORTIFHUNG,
        1000,
        ctypes.byref(result),
    )


def _update_windows_terminal_profile(
    family_name: str,
    settings_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Create a one-time backup of Windows Terminal settings and upsert AIOS CLI profile."""
    resolved_root = (repo_root or _default_repo_root()).resolve()
    target = settings_path or _wt_settings_path()
    if not target.exists():
        return {
            "wt_settings_path": str(target),
            "wt_backup_created": False,
            "wt_profile_status": "settings_not_found",
            "wt_guid": WT_PROFILE_GUID,
        }

    backup_path = target.with_name("settings.json.aios.bak")
    backup_created = False
    if not backup_path.exists():
        shutil.copy2(target, backup_path)
        backup_created = True

    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {target}")

    profiles = data.setdefault("profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError(f"Expected `profiles` object in {target}")

    profile_list = profiles.setdefault("list", [])
    if not isinstance(profile_list, list):
        raise ValueError(f"Expected `profiles.list` array in {target}")

    desired_profile: dict[str, Any] = {
        "guid": WT_PROFILE_GUID,
        "name": WT_PROFILE_NAME,
        "commandline": _build_wt_commandline(resolved_root),
        "startingDirectory": str(resolved_root),
        "font": {
            "face": family_name,
            "size": WT_FONT_SIZE,
        },
    }

    existing_idx: int | None = None
    for idx, entry in enumerate(profile_list):
        if (
            isinstance(entry, dict)
            and str(entry.get("guid", "")).lower() == WT_PROFILE_GUID.lower()
        ):
            existing_idx = idx
            break

    if existing_idx is not None:
        updated = dict(profile_list[existing_idx])
        updated.update(desired_profile)
        profile_list[existing_idx] = updated
        status = "updated"
    else:
        profile_list.append(desired_profile)
        status = "added"

    target.write_text(
        json.dumps(data, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "wt_settings_path": str(target),
        "wt_backup_path": str(backup_path),
        "wt_backup_created": backup_created,
        "wt_profile_status": status,
        "wt_guid": WT_PROFILE_GUID,
    }


def _select_family_name(parsed_fonts: list[dict[str, str]]) -> str:
    """Pick the canonical family name from parsed TTF metadata."""
    for meta in parsed_fonts:
        if meta.get("subfamily", "").lower() == "regular" and meta.get("family_name"):
            return meta["family_name"]
    for meta in parsed_fonts:
        if meta.get("preferred_family"):
            return meta["preferred_family"]
    for meta in parsed_fonts:
        if meta.get("family_name"):
            return meta["family_name"]
    return "Obel Mono"


def install_obel_mono(
    url: str = OBEL_MONO_URL,
    timeout: int = 30,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Download Obel Mono TTFs, inspect font metadata, install/register, and configure WT."""
    resolved_root = (repo_root or _default_repo_root()).resolve()
    fonts_dir = _windows_fonts_dir()
    fonts_dir.mkdir(parents=True, exist_ok=True)

    installed_files: list[str] = []
    registry_entries: list[dict[str, str]] = []
    parsed_fonts: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="aios_obel_mono_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        zip_path = tmp_path / "ObelMono.zip"

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AIOS-CLI-FontSetup/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            zip_path.write_bytes(resp.read())

        extract_dir = tmp_path / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        ttf_files = sorted(
            p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".ttf"
        )
        if not ttf_files:
            raise FileNotFoundError(f"No .ttf files found in archive from {url}")

        seen_reg_names: set[str] = set()
        for src_ttf in ttf_files:
            meta = parse_ttf_names(src_ttf)
            meta["filename"] = src_ttf.name
            parsed_fonts.append(meta)

            dest_ttf = fonts_dir / src_ttf.name
            if not (dest_ttf.exists() and dest_ttf.read_bytes() == src_ttf.read_bytes()):
                try:
                    shutil.copy2(src_ttf, dest_ttf)
                except PermissionError:
                    if sys.platform == "win32":
                        ctypes.windll.gdi32.RemoveFontResourceW(str(dest_ttf))
                        try:
                            shutil.copy2(src_ttf, dest_ttf)
                        except PermissionError:
                            if not dest_ttf.exists():
                                raise
                    else:
                        raise
            installed_files.append(str(dest_ttf))

            reg_value_name = f"{meta['full_name']} (TrueType)"
            if reg_value_name in seen_reg_names:
                disambiguator = "Variable" if "[wght]" in src_ttf.name else src_ttf.stem
                reg_value_name = f"{meta['full_name']} {disambiguator} (TrueType)"
            seen_reg_names.add(reg_value_name)

            if sys.platform == "win32":
                reg_name = _register_and_notify_windows_font(dest_ttf, reg_value_name)
                registry_entries.append({"name": reg_name, "path": str(dest_ttf)})

        if sys.platform == "win32":
            _broadcast_font_change()

    detected_family = _select_family_name(parsed_fonts)
    wt_result = _update_windows_terminal_profile(detected_family, repo_root=resolved_root)

    return {
        "url": url,
        "family_name": detected_family,
        "fonts_dir": str(fonts_dir),
        "installed_files": installed_files,
        "parsed_fonts": parsed_fonts,
        "registry_entries": registry_entries,
        **wt_result,
    }


def main() -> int:
    """CLI entrypoint for `python -m aios_cli.font_setup`."""
    summary = install_obel_mono()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
