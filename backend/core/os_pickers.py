"""Cross-OS native file & folder pickers (Windows, macOS, Linux).

Strictly uses parameterized list arguments with subprocess.run (no shell=True).
Ensures dialogs open in front of the browser window and raises real errors
instead of silently returning None when a dialog tool fails.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Sequence


class PickerError(RuntimeError):
    """Raised when the OS native dialog fails for a reason other than user cancel."""


def _run(cmd: Sequence[str]) -> tuple[int, str, str]:
    proc = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def _parse_lines(out: str) -> list[str]:
    return [line.strip() for line in out.splitlines() if line.strip()]


def _ps_quote(value: str) -> str:
    """Safely quotes a value for PowerShell single-quoted literals."""
    return "'" + value.replace("'", "''") + "'"


def _as_quote(value: str) -> str:
    """Safely quotes a value for AppleScript double-quoted literals."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _is_macos_cancel(stderr: str) -> bool:
    low = stderr.lower()
    return "-128" in low or "user canceled" in low or "user cancelled" in low


def _ensure_linux_display() -> None:
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise PickerError(
            "No graphical desktop session detected (DISPLAY and WAYLAND_DISPLAY are unset). "
            "Run FaceNest inside a desktop session to open native file/folder dialogs."
        )


def _tkinter_pick(mode: str, *, title: str, multiple: bool = False, label: str = "Files", pattern: str = "*", default_name: str = "", extension: str = "") -> list[str]:
    if platform.system() == "Linux":
        _ensure_linux_display()
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise PickerError(f"tkinter fallback is unavailable: {exc}") from exc

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.lift()
        root.focus_force()
        root.update()

        if mode == "folder":
            chosen = filedialog.askdirectory(parent=root, title=title)
            return [chosen] if chosen else []
        if mode == "save":
            chosen = filedialog.asksaveasfilename(
                parent=root,
                title=title,
                initialfile=default_name,
                defaultextension=extension,
                filetypes=[(f"{extension} files", f"*{extension}"), ("All files", "*.*")] if extension else [("All files", "*.*")],
            )
            return [chosen] if chosen else []
        if multiple:
            picked = filedialog.askopenfilenames(
                parent=root,
                title=title,
                filetypes=[(label, pattern), ("All files", "*.*")],
            )
            return list(picked)
        picked_one = filedialog.askopenfilename(
            parent=root,
            title=title,
            filetypes=[(label, pattern), ("All files", "*.*")],
        )
        return [picked_one] if picked_one else []
    except PickerError:
        raise
    except Exception as exc:
        raise PickerError(f"Native dialog failed (tkinter): {exc}") from exc
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def pick_folder(title: str = "Choose a folder") -> str | None:
    sys_name = platform.system()

    if sys_name == "Darwin":
        if shutil.which("osascript"):
            script = (
                "tell current application\n"
                "  activate\n"
                f"  set chosen to choose folder with prompt {_as_quote(title)}\n"
                "  return POSIX path of chosen\n"
                "end tell"
            )
            code, out, err = _run(["osascript", "-e", script])
            if code == 0:
                return out.rstrip("/") or None
            if _is_macos_cancel(err):
                return None
            raise PickerError(f"macOS folder dialog failed: {err or f'exit code {code}'}")

    if sys_name == "Windows":
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            script = (
                "$ErrorActionPreference = 'Stop'; "
                "Add-Type -AssemblyName System.Windows.Forms; "
                "[System.Windows.Forms.Application]::EnableVisualStyles(); "
                "$owner = New-Object System.Windows.Forms.Form; "
                "$owner.TopMost = $true; $owner.ShowInTaskbar = $false; "
                "$owner.StartPosition = 'CenterScreen'; $owner.Width = 0; $owner.Height = 0; "
                "$owner.Show(); $owner.Activate(); "
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                f"$d.Description = {_ps_quote(title)}; "
                "$d.ShowNewFolderButton = $true; "
                "try { if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath } } "
                "finally { $owner.Close(); $owner.Dispose(); $d.Dispose() }"
            )
            code, out, err = _run([ps, "-NoProfile", "-STA", "-Command", script])
            if code == 0:
                return out or None
            raise PickerError(f"Windows folder dialog failed: {err or f'exit code {code}'}")

    if sys_name == "Linux":
        _ensure_linux_display()
        if shutil.which("zenity"):
            code, out, err = _run(["zenity", "--file-selection", "--directory", f"--title={title}"])
            if code == 0:
                return out or None
            if code == 1 and "cannot open display" not in err.lower():
                return None
            raise PickerError(f"zenity folder dialog failed: {err or f'exit code {code}'}")
        if shutil.which("kdialog"):
            code, out, err = _run(["kdialog", "--title", title, "--getexistingdirectory", str(Path.home())])
            if code == 0:
                return out or None
            if code == 1 and not err:
                return None
            raise PickerError(f"kdialog folder dialog failed: {err or f'exit code {code}'}")

    picked = _tkinter_pick("folder", title=title)
    return picked[0] if picked else None


def pick_files(
    *,
    title: str = "Choose files",
    multiple: bool = True,
    kind: str = "image",
) -> list[str]:
    filters = {
        "image": ("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.heic *.heif"),
        "video": ("Videos", "*.mp4 *.mov *.avi *.mkv *.webm *.m4v *.3gp"),
        "audio": ("Audio", "*.mp3 *.wav *.m4a *.aac *.flac"),
    }
    label, pattern = filters.get(kind, filters["image"])
    sys_name = platform.system()

    if sys_name == "Darwin":
        if shutil.which("osascript"):
            multi_clause = " with multiple selections allowed" if multiple else ""
            script = (
                "tell current application\n"
                "  activate\n"
                f"  set chosen to choose file with prompt {_as_quote(title)}{multi_clause}\n"
                "  if class of chosen is list then\n"
                '    set out to ""\n'
                "    repeat with f in chosen\n"
                "      set out to out & POSIX path of f & linefeed\n"
                "    end repeat\n"
                "    return out\n"
                "  else\n"
                "    return POSIX path of chosen\n"
                "  end if\n"
                "end tell"
            )
            code, out, err = _run(["osascript", "-e", script])
            if code == 0:
                return _parse_lines(out) if out else []
            if _is_macos_cancel(err):
                return []
            raise PickerError(f"macOS file dialog failed: {err or f'exit code {code}'}")

    if sys_name == "Windows":
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            win_pat = pattern.replace(" ", ";")
            multi_flag = "$true" if multiple else "$false"
            filter_str = f"{label}|{win_pat}|All files|*.*"
            script = (
                "$ErrorActionPreference = 'Stop'; "
                "Add-Type -AssemblyName System.Windows.Forms; "
                "[System.Windows.Forms.Application]::EnableVisualStyles(); "
                "$owner = New-Object System.Windows.Forms.Form; "
                "$owner.TopMost = $true; $owner.ShowInTaskbar = $false; "
                "$owner.StartPosition = 'CenterScreen'; $owner.Width = 0; $owner.Height = 0; "
                "$owner.Show(); $owner.Activate(); "
                "$d = New-Object System.Windows.Forms.OpenFileDialog; "
                f"$d.Title = {_ps_quote(title)}; "
                f"$d.Multiselect = {multi_flag}; "
                f"$d.Filter = {_ps_quote(filter_str)}; "
                "try { if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { $d.FileNames | ForEach-Object { Write-Output $_ } } } "
                "finally { $owner.Close(); $owner.Dispose(); $d.Dispose() }"
            )
            code, out, err = _run([ps, "-NoProfile", "-STA", "-Command", script])
            if code == 0:
                return _parse_lines(out) if out else []
            raise PickerError(f"Windows file dialog failed: {err or f'exit code {code}'}")

    if sys_name == "Linux":
        _ensure_linux_display()
        if shutil.which("zenity"):
            cmd = [
                "zenity",
                "--file-selection",
                f"--title={title}",
                f"--file-filter={label} | {pattern}",
            ]
            if multiple:
                cmd.extend(["--multiple", "--separator=\n"])
            code, out, err = _run(cmd)
            if code == 0:
                return _parse_lines(out) if out else []
            if code == 1 and "cannot open display" not in err.lower():
                return []
            raise PickerError(f"zenity file dialog failed: {err or f'exit code {code}'}")
        if shutil.which("kdialog"):
            cmd = ["kdialog", "--title", title, "--getopenfilename", str(Path.home()), pattern]
            if multiple:
                cmd.extend(["--multiple", "--separate-output"])
            code, out, err = _run(cmd)
            if code == 0:
                return _parse_lines(out) if out else []
            if code == 1 and not err:
                return []
            raise PickerError(f"kdialog file dialog failed: {err or f'exit code {code}'}")

    return _tkinter_pick("file", title=title, multiple=multiple, label=label, pattern=pattern)


def pick_save_file(
    *,
    title: str = "Save output file",
    default_name: str = "facenest_output.mp4",
    extension: str = ".mp4",
) -> str | None:
    sys_name = platform.system()

    if sys_name == "Darwin":
        if shutil.which("osascript"):
            script = (
                "tell current application\n"
                "  activate\n"
                f"  set chosen to choose file name with prompt {_as_quote(title)} default name {_as_quote(default_name)}\n"
                "  return POSIX path of chosen\n"
                "end tell"
            )
            code, out, err = _run(["osascript", "-e", script])
            if code == 0 and out:
                return out if out.lower().endswith(extension.lower()) else out + extension
            if _is_macos_cancel(err):
                return None
            raise PickerError(f"macOS save dialog failed: {err or f'exit code {code}'}")

    if sys_name == "Windows":
        ps = shutil.which("powershell") or shutil.which("pwsh")
        if ps:
            filter_str = f"{extension} files|*{extension}|All files|*.*"
            script = (
                "$ErrorActionPreference = 'Stop'; "
                "Add-Type -AssemblyName System.Windows.Forms; "
                "[System.Windows.Forms.Application]::EnableVisualStyles(); "
                "$owner = New-Object System.Windows.Forms.Form; "
                "$owner.TopMost = $true; $owner.ShowInTaskbar = $false; "
                "$owner.StartPosition = 'CenterScreen'; $owner.Width = 0; $owner.Height = 0; "
                "$owner.Show(); $owner.Activate(); "
                "$d = New-Object System.Windows.Forms.SaveFileDialog; "
                f"$d.Title = {_ps_quote(title)}; "
                f"$d.FileName = {_ps_quote(default_name)}; "
                f"$d.Filter = {_ps_quote(filter_str)}; "
                f"$d.DefaultExt = {_ps_quote(extension.lstrip('.'))}; "
                "try { if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName } } "
                "finally { $owner.Close(); $owner.Dispose(); $d.Dispose() }"
            )
            code, out, err = _run([ps, "-NoProfile", "-STA", "-Command", script])
            if code == 0:
                if not out:
                    return None
                return out if out.lower().endswith(extension.lower()) else out + extension
            raise PickerError(f"Windows save dialog failed: {err or f'exit code {code}'}")

    if sys_name == "Linux":
        _ensure_linux_display()
        if shutil.which("zenity"):
            code, out, err = _run(
                [
                    "zenity",
                    "--file-selection",
                    "--save",
                    "--confirm-overwrite",
                    f"--title={title}",
                    f"--filename={default_name}",
                ]
            )
            if code == 0 and out:
                return out if out.lower().endswith(extension.lower()) else out + extension
            if code == 1 and "cannot open display" not in err.lower():
                return None
            raise PickerError(f"zenity save dialog failed: {err or f'exit code {code}'}")
        if shutil.which("kdialog"):
            code, out, err = _run(
                ["kdialog", "--title", title, "--getsavefilename", str(Path.home() / default_name), f"*{extension}"]
            )
            if code == 0 and out:
                return out if out.lower().endswith(extension.lower()) else out + extension
            if code == 1 and not err:
                return None
            raise PickerError(f"kdialog save dialog failed: {err or f'exit code {code}'}")

    picked = _tkinter_pick("save", title=title, default_name=default_name, extension=extension)
    if not picked:
        return None
    out = picked[0]
    return out if out.lower().endswith(extension.lower()) else out + extension
