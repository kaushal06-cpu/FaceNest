"""Cross-OS native file & folder pickers (Windows, macOS, Linux).

Strictly uses parameterized list arguments with subprocess.run (no shell=True).
Falls back cleanly to tkinter when native CLI tools are unavailable.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path
from typing import Sequence


def _run(cmd: Sequence[str]) -> tuple[int, str]:
    proc = subprocess.run(list(cmd), capture_output=True, text=True, check=False)
    return proc.returncode, (proc.stdout or "").strip()


def _parse_lines(out: str) -> list[str]:
    return [line.strip() for line in out.splitlines() if line.strip()]


def pick_folder(title: str = "Choose a folder") -> str | None:
    sys_name = platform.system()

    if sys_name == "Darwin" and shutil.which("osascript"):
        code, out = _run(
            ["osascript", "-e", f'POSIX path of (choose folder with prompt "{title}")']
        )
        if code == 0 and out:
            return out.rstrip("/")
        if code != 0:
            return None

    if sys_name == "Windows" and shutil.which("powershell"):
        script = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog;"
            f"$d.Description = '{title}';"
            "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"
        )
        code, out = _run(["powershell", "-NoProfile", "-Command", script])
        return out if code == 0 and out else None

    if sys_name == "Linux":
        if shutil.which("zenity"):
            code, out = _run(["zenity", "--file-selection", "--directory", f"--title={title}"])
            return out if code == 0 and out else None
        if shutil.which("kdialog"):
            code, out = _run(["kdialog", "--getexistingdirectory", str(Path.home())])
            return out if code == 0 and out else None

    # Fallback: tkinter
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(title=title)
    root.destroy()
    return selected or None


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

    if sys_name == "Darwin" and shutil.which("osascript"):
        multi_clause = " with multiple selections allowed" if multiple else ""
        script = (
            f'set chosen to choose file with prompt "{title}"{multi_clause}\n'
            "if class of chosen is list then\n"
            "  set out to \"\"\n"
            "  repeat with f in chosen\n"
            "    set out to out & POSIX path of f & linefeed\n"
            "  end repeat\n"
            "  return out\n"
            "else\n"
            "  return POSIX path of chosen\n"
            "end if"
        )
        code, out = _run(["osascript", "-e", script])
        return _parse_lines(out) if code == 0 and out else []

    if sys_name == "Windows" and shutil.which("powershell"):
        win_pat = pattern.replace(" ", ";")
        multi_flag = "$true" if multiple else "$false"
        script = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$d = New-Object System.Windows.Forms.OpenFileDialog;"
            f"$d.Title = '{title}';"
            f"$d.Multiselect = {multi_flag};"
            f"$d.Filter = '{label}|{win_pat}|All files|*.*';"
            "if ($d.ShowDialog() -eq 'OK') { $d.FileNames | ForEach-Object { Write-Output $_ } }"
        )
        code, out = _run(["powershell", "-NoProfile", "-Command", script])
        return _parse_lines(out) if code == 0 and out else []

    if sys_name == "Linux":
        if shutil.which("zenity"):
            cmd = [
                "zenity",
                "--file-selection",
                f"--title={title}",
                f"--file-filter={label} | {pattern}",
            ]
            if multiple:
                cmd.extend(["--multiple", "--separator=\n"])
            code, out = _run(cmd)
            return _parse_lines(out) if code == 0 and out else []
        if shutil.which("kdialog"):
            cmd = ["kdialog", "--getopenfilename", str(Path.home()), pattern]
            if multiple:
                cmd.extend(["--multiple", "--separate-output"])
            code, out = _run(cmd)
            return _parse_lines(out) if code == 0 and out else []

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if multiple:
        picked = filedialog.askopenfilenames(title=title, filetypes=[(label, pattern), ("All files", "*.*")])
        root.destroy()
        return list(picked)
    picked_one = filedialog.askopenfilename(title=title, filetypes=[(label, pattern), ("All files", "*.*")])
    root.destroy()
    return [picked_one] if picked_one else []


def pick_save_file(
    *,
    title: str = "Save output file",
    default_name: str = "facenest_output.mp4",
    extension: str = ".mp4",
) -> str | None:
    sys_name = platform.system()

    if sys_name == "Darwin" and shutil.which("osascript"):
        code, out = _run(
            [
                "osascript",
                "-e",
                f'POSIX path of (choose file name with prompt "{title}" default name "{default_name}")',
            ]
        )
        if code == 0 and out:
            return out if out.lower().endswith(extension.lower()) else out + extension
        return None

    if sys_name == "Windows" and shutil.which("powershell"):
        script = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$d = New-Object System.Windows.Forms.SaveFileDialog;"
            f"$d.Title = '{title}';"
            f"$d.FileName = '{default_name}';"
            f"$d.Filter = '*{extension}|*{extension}';"
            "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"
        )
        code, out = _run(["powershell", "-NoProfile", "-Command", script])
        return out if code == 0 and out else None

    if sys_name == "Linux" and shutil.which("zenity"):
        code, out = _run(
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
        return None

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.asksaveasfilename(
        title=title,
        initialfile=default_name,
        defaultextension=extension,
    )
    root.destroy()
    return selected or None
