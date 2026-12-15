"""TM3D の「自分の地図」フォルダー（TM3D Viewer と TM3D 地図作成で共通）。

既定は「ドキュメント\\TM3D 地図」。HKCU\\Software\\TM3D の値 MapLibrary で別のフォルダーにできる。
地図作成ソフトはここに .tm3d を保存し、ビューアはここにある地図を「自分の地図」として並べる。
"""
from __future__ import annotations

import os
import shlex
import sys

FOLDER_NAME = "TM3D 地図"
REG_KEY = r"Software\TM3D"
REG_VALUE = "MapLibrary"
VIEWER_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\TM3DViewer"
VIEWER_EXE = "TM3D Viewer.exe"


def documents_dir():
    """ドキュメント（OneDrive に移したときもその場所）"""
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:     # CSIDL_PERSONAL
                docs = buf.value
        except Exception:  # noqa: BLE001
            pass
    return docs


def _reg_get(root_name, key, value):
    if sys.platform != "win32":
        return None
    try:
        import winreg
        root = getattr(winreg, root_name)
        with winreg.OpenKey(root, key) as k:
            return winreg.QueryValueEx(k, value)[0]
    except OSError:
        return None


def library_dir(create=True):
    """自分の地図を置くフォルダー"""
    d = os.environ.get("TM3D_LIBRARY") or _reg_get("HKEY_CURRENT_USER", REG_KEY, REG_VALUE)
    if not d:
        d = os.path.join(documents_dir(), FOLDER_NAME)
    d = os.path.abspath(os.path.expandvars(d))
    if create:
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass
    return d


def set_library_dir(path):
    """保存先を変える（None で既定に戻す）。両方のソフトが同じ値を読む"""
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, REG_KEY) as k:
        if path:
            winreg.SetValueEx(k, REG_VALUE, 0, winreg.REG_SZ, os.path.abspath(path))
        else:
            try:
                winreg.DeleteValue(k, REG_VALUE)
            except OSError:
                pass


def list_maps(folder=None):
    """フォルダーの .tm3d（下のフォルダーも 1 段だけ見る）を新しい順に"""
    folder = folder or library_dir(create=False)
    out = []
    if not os.path.isdir(folder):
        return out
    for entry in os.scandir(folder):
        if entry.is_file() and entry.name.lower().endswith(".tm3d"):
            out.append(entry.path)
        elif entry.is_dir() and not entry.name.startswith("."):
            try:
                out += [e.path for e in os.scandir(entry.path)
                        if e.is_file() and e.name.lower().endswith(".tm3d")]
            except OSError:
                pass
    out.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return out


def unique_path(folder, name):
    """同じ名前があるときは「名前 (2).tm3d」のようにずらす"""
    base, ext = os.path.splitext(name)
    p, i = os.path.join(folder, name), 2
    while os.path.exists(p):
        p = os.path.join(folder, f"{base} ({i}){ext}")
        i += 1
    return p


# ------------------------------------------------------------------ インストールした TM3D Viewer を探す
def _exe_in(folder):
    """インストール先から本体の EXE を探す（3.x は app\\ の中に入っている）"""
    if not folder:
        return None
    for p in (os.path.join(folder, "app", VIEWER_EXE), os.path.join(folder, VIEWER_EXE),
              os.path.join(folder, "viewer", VIEWER_EXE)):
        if os.path.isfile(p):
            return p
    return None


def _exe_from_command(cmd):
    """'"C:\\...\\TM3D Viewer.exe" "%1"' から EXE の場所を取り出す"""
    if not cmd:
        return None
    try:
        parts = shlex.split(cmd, posix=False)
    except ValueError:
        parts = cmd.split('"')[1:2]
    if not parts:
        return None
    p = os.path.expandvars(parts[0].strip('"'))
    return p if os.path.isfile(p) and p.lower().endswith(".exe") else None


def find_viewer():
    """TM3D Viewer.exe の場所。見つからなければ None"""
    cands = []
    for root in ("HKEY_CURRENT_USER", "HKEY_LOCAL_MACHINE"):
        loc = _reg_get(root, VIEWER_KEY, "InstallLocation")
        cands.append(_exe_in(loc))
        icon = _reg_get(root, VIEWER_KEY, "DisplayIcon")
        if icon:
            cands.append(_exe_in(os.path.dirname(str(icon).split(",")[0].strip('"'))))
    for key in (r"Software\Classes\TM3D.Map\shell\open\command",
                rf"Software\Classes\Applications\{VIEWER_EXE}\shell\open\command"):
        cands.append(_exe_from_command(_reg_get("HKEY_CURRENT_USER", key, "")))
    if sys.platform == "win32":
        try:     # .tm3d に関連付けられている EXE（どこに入れても見つかる）
            import ctypes
            from ctypes import wintypes
            n = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(1024)
            # ASSOCF_NONE, ASSOCSTR_EXECUTABLE = 2
            if ctypes.windll.shlwapi.AssocQueryStringW(0, 2, ".tm3d", "open", buf, ctypes.byref(n)) == 0:
                p = buf.value
                if os.path.basename(p).lower() == VIEWER_EXE.lower():
                    cands.append(p)
        except Exception:  # noqa: BLE001
            pass
    local = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
    for d in (os.path.join(local, "Programs", "TM3D Viewer"),
              os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "TM3D Viewer"),
              os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "TM3D Viewer")):
        cands.append(_exe_in(d))
    for p in cands:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None
