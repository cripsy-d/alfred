"""Local desktop and file tools exposed to the cloud assistant."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import uuid
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None


OS_NAME = platform.system()
_ALLOWED_LOCATIONS = {"desktop", "documents", "downloads"}


def _allowed_root(location: str) -> Path:
    name = location.strip().lower()
    if name not in _ALLOWED_LOCATIONS:
        raise ValueError("Choose Desktop, Documents, or Downloads.")
    home = Path.home()
    # Windows known folders may be redirected (for example into OneDrive).
    if OS_NAME == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            guid_text = {
                "desktop": "B4BFCC3A-DB2C-424C-B029-7FE99A87C641",
                "documents": "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
                "downloads": "374DE290-123F-4565-9164-39C4925E467B",
            }[name]
            class GUID(ctypes.Structure):
                _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]
            folder_id = GUID.from_buffer_copy(uuid.UUID(guid_text).bytes_le)
            path_ptr = wintypes.LPWSTR()
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(folder_id), 0, None, ctypes.byref(path_ptr)) == 0:
                try:
                    if path_ptr.value:
                        return Path(path_ptr.value)
                finally:
                    ctypes.windll.ole32.CoTaskMemFree(path_ptr)
        except (AttributeError, OSError, ValueError):
            pass
    return home / {"desktop": "Desktop", "documents": "Documents", "downloads": "Downloads"}[name]


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def get_system_status() -> str:
    """Return CPU, memory, and battery status."""
    if psutil is None:
        return "System status is unavailable because psutil is not installed."
    cpu = psutil.cpu_percent(interval=0.3)
    ram = psutil.virtual_memory().percent
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, OSError):
        battery = None
    battery_text = f" Battery is at {battery.percent:.0f}%." if battery else ""
    return f"CPU load is {cpu:.0f}%, memory usage is {ram:.0f}%.{battery_text}"


def open_application(app_name: str) -> str:
    """Open a common desktop application by name."""
    app = app_name.strip().lower()
    if not app:
        return "Please name the application to open."
    try:
        if OS_NAME == "Windows":
            mapping = {
                "browser": ["cmd", "/c", "start", "", "https://www.google.com"],
                "chrome": ["cmd", "/c", "start", "", "chrome"],
                "notepad": ["notepad.exe"],
                "code": ["code"],
                "calculator": ["calc.exe"],
                "terminal": ["wt.exe"],
            }
            command = mapping.get(app, [app_name.strip()])
            subprocess.Popen(command, shell=False)
        elif OS_NAME == "Darwin":
            mapping = {"browser": "Safari", "code": "Visual Studio Code", "notepad": "TextEdit", "calculator": "Calculator", "terminal": "Terminal"}
            subprocess.Popen(["open", "-a", mapping.get(app, app_name.strip())])
        else:
            mapping = {"browser": "xdg-open", "chrome": "google-chrome", "notepad": "gedit", "calculator": "gnome-calculator", "terminal": "x-terminal-emulator"}
            subprocess.Popen([mapping.get(app, app_name.strip())])
        return f"Successfully requested launch of {app_name}."
    except (OSError, ValueError) as exc:
        return f"Failed to open {app_name}: {exc}"


def search_files(keyword: str, folder: str = "Desktop") -> str:
    """Search file names under Desktop, Documents, or Downloads (up to 10 results)."""
    try:
        base_dir = _allowed_root(folder)
    except ValueError as exc:
        return str(exc)
    if not base_dir.is_dir():
        return f"The {folder} folder does not exist."
    needle = keyword.strip().casefold()
    matches: list[str] = []
    try:
        for root, dirs, files in os.walk(base_dir, onerror=lambda _exc: None):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if needle in filename.casefold():
                    matches.append(str(Path(root) / filename))
                    if len(matches) == 10:
                        break
            if len(matches) == 10:
                break
    except OSError as exc:
        return f"Could not search {folder}: {exc}"
    return f"Found: {', '.join(matches)}" if matches else f"No files matching '{keyword}' found in {folder}."


def create_folder(folder_name: str, location: str = "Desktop") -> str:
    """Create a named folder directly inside an approved user folder."""
    name = folder_name.strip()
    if not name or name in {".", ".."} or Path(name).name != name or any(c in name for c in ("/", "\\", "\0")):
        return "Please provide a simple folder name without a path."
    try:
        root = _allowed_root(location)
        target = root / name
        if not _inside(target, root):
            return "That folder name is not allowed."
        target.mkdir(parents=True, exist_ok=True)
        return f"Created directory at {target}."
    except (OSError, ValueError) as exc:
        return f"Could not create folder: {exc}"


def move_file(source_path: str, destination_folder: str) -> str:
    """Move a file from an approved user folder to another approved user folder."""
    try:
        source = Path(source_path).expanduser().resolve(strict=True)
        allowed_roots = [_allowed_root(name) for name in _ALLOWED_LOCATIONS]
        if not any(_inside(source, root) for root in allowed_roots):
            return "For safety, files can only be moved from Desktop, Documents, or Downloads."
        if not source.is_file():
            return f"Source is not a file: {source}"
        dest_root = _allowed_root(destination_folder)
        dest_root.mkdir(parents=True, exist_ok=True)
        destination = dest_root / source.name
        if destination.exists():
            return f"A file named {source.name} already exists in {destination_folder}."
        shutil.move(str(source), str(destination))
        return f"Moved {source.name} to {destination_folder}."
    except (OSError, ValueError) as exc:
        return f"Could not move file: {exc}"
