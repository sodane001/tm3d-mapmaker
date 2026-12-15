"""TM3D 地図作成 セットアップ（インストーラー兼アンインストーラー）。

管理者権限は不要（ユーザーごとのインストール）。TM3D Viewer とは別のアプリとして入り、別々にアンインストールできる。
    TM3D_MapMaker_Setup_<版>.exe                        画面に従ってインストール
    TM3D_MapMaker_Setup_<版>.exe /S [/D=フォルダ] [/nodesktop]   無人インストール
    uninstall.exe [/S]                                  アンインストール（「設定 > アプリ」からも可）

インストールするもの:
    <インストール先>/app/TM3D Map Maker.exe   地図作成ソフト（PySide6。地図の生成・光の焼き込みも内蔵）
    <インストール先>/docs/                    説明と形式の仕様
    スタートメニュー（とデスクトップ）のショートカット
作った地図は TM3D Viewer と共通の「ドキュメント\\TM3D 地図」、地域定義と取得したデータは
「ドキュメント\\TM3D 地図作成」に置く（どちらもアンインストールしても消さない）。
"""
from __future__ import annotations

import ctypes
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import winreg
import zipfile

APP = "TM3D 地図作成"
EXE = "TM3D Map Maker.exe"
LNK = "TM3D 地図作成.lnk"
ICON = "tm3d_mapmaker.ico"
PUBLISHER = "TM3D Project"
UNINST_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\TM3DMapMaker"
VIEWER_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\TM3DViewer"
DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "Programs", "TM3D Map Maker")
BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
PAYLOAD = os.path.join(BASE, "payload.zip")
SELF = sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _version():
    try:
        with open(os.path.join(BASE, "version.txt"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        with open(os.path.join(root, "tools", "map_maker_gui.py"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("APP_VERSION"):
                    return line.split("=", 1)[1].strip().strip('"')
        return "0.0.0"


VERSION = _version()


def args():
    a = {"silent": False, "dir": None, "desktop": True, "uninstall": False, "temp_dir": None}
    argv = sys.argv[1:]
    # /D= は引用符なしで空白を含んでもよい（次の「/」で始まるスイッチの手前までをフォルダーとみなす）
    switches = ("/s", "/silent", "/nodesktop", "/uninstall", "/from-temp=", "/d=")
    for i, x in enumerate(argv):
        if x.lower().startswith("/d="):
            j = i + 1
            while j < len(argv) and not argv[j].lower().startswith(switches):
                j += 1
            argv = argv[:i] + [" ".join(argv[i:j])] + argv[j:]
            break
    for x in argv:
        u = x.lower()
        if u in ("/s", "/silent"):
            a["silent"] = True
        elif u.startswith("/d="):
            a["dir"] = x[3:]
        elif u == "/nodesktop":
            a["desktop"] = False
        elif u == "/uninstall":
            a["uninstall"] = True
        elif u.startswith("/from-temp="):
            a["temp_dir"] = x[len("/from-temp="):]
    if os.path.basename(SELF).lower().startswith("uninstall"):
        a["uninstall"] = True
    return a


def installed_dir(key=UNINST_KEY):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            return winreg.QueryValueEx(k, "InstallLocation")[0]
    except OSError:
        return None


def payload_size():
    with zipfile.ZipFile(PAYLOAD) as z:
        return sum(i.file_size for i in z.infolist())


def stop_running_app():
    subprocess.run(["taskkill", "/F", "/IM", EXE], capture_output=True, creationflags=NO_WINDOW)
    time.sleep(0.3)


def powershell(script, env):
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                   env=dict(os.environ, **env), capture_output=True, creationflags=NO_WINDOW)


SHORTCUT_PS = r"""
$w = New-Object -ComObject WScript.Shell
$targets = @([Environment]::GetFolderPath('Programs'))
if ($env:TM3D_DESKTOP -eq '1') { $targets += [Environment]::GetFolderPath('Desktop') }
foreach ($d in $targets) {
  $s = $w.CreateShortcut((Join-Path $d $env:TM3D_LNK))
  $s.TargetPath = $env:TM3D_EXE
  $s.WorkingDirectory = $env:TM3D_DIR
  $s.IconLocation = $env:TM3D_ICON
  $s.Description = '地図の上で範囲を選んで、TM3D の 3D 地図を作る'
  $s.Save()
}
"""
UNSHORTCUT_PS = r"""
foreach ($d in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) {
  $p = Join-Path $d $env:TM3D_LNK
  if (Test-Path $p) { Remove-Item $p -Force }
}
"""


def set_value(root, path, name, value, kind=winreg.REG_SZ):
    with winreg.CreateKey(root, path) as k:
        winreg.SetValueEx(k, name, 0, kind, value)


def delete_tree(root, path):
    try:
        with winreg.OpenKey(root, path, 0, winreg.KEY_ALL_ACCESS) as k:
            while True:
                try:
                    sub = winreg.EnumKey(k, 0)
                except OSError:
                    break
                delete_tree(root, path + "\\" + sub)
        winreg.DeleteKey(root, path)
    except OSError:
        pass


def install(opts, progress=lambda f, msg: None):
    d = opts["dir"]
    progress(0.0, "準備しています…")
    stop_running_app()
    os.makedirs(d, exist_ok=True)
    shutil.rmtree(os.path.join(d, "app"), ignore_errors=True)   # 前の版のプログラムは消してから入れ直す
    with zipfile.ZipFile(PAYLOAD) as z:
        items = z.infolist()
        total = sum(i.file_size for i in items) or 1
        done = 0
        for i in items:
            out = os.path.join(d, *i.filename.split("/"))
            if i.is_dir():
                os.makedirs(out, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(i) as src, open(out, "wb") as dst:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)
                    done += len(buf)
                    progress(0.9 * done / total, f"ファイルをコピーしています… {i.filename}")
    progress(0.92, "アンインストーラーを登録しています…")
    uninst = os.path.join(d, "uninstall.exe")
    exe = os.path.join(d, "app", EXE)
    icon = os.path.join(d, ICON)
    H = winreg.HKEY_CURRENT_USER
    size_kb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) // 1024
    for name, val in (("DisplayName", APP), ("DisplayVersion", VERSION), ("Publisher", PUBLISHER),
                      ("DisplayIcon", icon), ("InstallLocation", d),
                      ("UninstallString", f'"{uninst}"'), ("QuietUninstallString", f'"{uninst}" /S')):
        set_value(H, UNINST_KEY, name, val)
    for name, val in (("EstimatedSize", size_kb), ("NoModify", 1), ("NoRepair", 1)):
        set_value(H, UNINST_KEY, name, val, winreg.REG_DWORD)
    progress(0.97, "ショートカットを作っています…")
    powershell(SHORTCUT_PS, {"TM3D_EXE": exe, "TM3D_DIR": d, "TM3D_ICON": icon, "TM3D_LNK": LNK,
                             "TM3D_DESKTOP": "1" if opts["desktop"] else "0"})
    try:
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)
    except Exception:  # noqa: BLE001
        pass
    progress(1.0, "完了しました")


def uninstall(d):
    stop_running_app()
    powershell(UNSHORTCUT_PS, {"TM3D_LNK": LNK})
    H = winreg.HKEY_CURRENT_USER
    delete_tree(H, UNINST_KEY)
    if d and os.path.isdir(d):
        # 自分で入れたものだけ消す（ドキュメントの地図・地域定義は別の場所なので触らない）
        for sub in ("app", "docs"):
            shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
        for f in (ICON, "uninstall.exe", "LICENSE.txt"):
            for _ in range(20):   # 元の uninstall.exe が終了するまで少し待つ
                try:
                    os.remove(os.path.join(d, f))
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.25)
        try:
            os.rmdir(d)   # 空のときだけ消える
        except OSError:
            pass
    # 地図作成ソフトが覚えている最後の場所（QSettings: HKCU\Software\TM3D\MapMaker）
    delete_tree(H, r"Software\TM3D\MapMaker")


def relaunch_from_temp(d, silent):
    """uninstall.exe 自身はインストール先にあって消せないため、一時フォルダへ写してから実行する"""
    tmp = os.path.join(tempfile.gettempdir(), f"tm3d_mapmaker_uninstall_{os.getpid()}.exe")
    shutil.copy2(SELF, tmp)
    cmd = [tmp, "/uninstall", f"/from-temp={d}"] + (["/S"] if silent else [])
    subprocess.Popen(cmd, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))


def schedule_self_delete():
    if getattr(sys, "frozen", False):
        subprocess.Popen(f'cmd /c ping -n 4 127.0.0.1 >nul & del /f /q "{SELF}"', creationflags=NO_WINDOW)


# ------------------------------------------------------------------ 画面
def run_gui_install(opts):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    total = payload_size() if os.path.exists(PAYLOAD) else 0
    root = tk.Tk()
    root.title(f"{APP} {VERSION} セットアップ")
    root.geometry("600x460")
    root.resizable(False, False)
    try:
        root.iconbitmap(os.path.join(BASE, ICON))
    except Exception:  # noqa: BLE001
        pass
    font = ("Yu Gothic UI", 10)
    root.option_add("*Font", font)
    banner = tk.Frame(root, bg="#17324a", height=74)
    banner.pack(fill="x")
    banner.pack_propagate(False)
    try:
        logo = tk.PhotoImage(file=os.path.join(BASE, "tm3d_mapmaker_64.png"))
        tk.Label(banner, image=logo, bg="#17324a").pack(side="left", padx=(16, 8))
    except Exception:  # noqa: BLE001
        logo = None  # noqa: F841
    tk.Label(banner, text="TM3D 地図作成", fg="white", bg="#17324a", font=("Yu Gothic UI", 15, "bold")).pack(side="left")
    tk.Label(banner, text=f"  v{VERSION}", fg="#a9c7e3", bg="#17324a").pack(side="left", pady=(6, 0))
    body = tk.Frame(root, padx=22, pady=14)
    body.pack(fill="both", expand=True)
    foot = tk.Frame(root, padx=16, pady=12)
    foot.pack(fill="x", side="bottom")
    ttk.Separator(root).pack(fill="x", side="bottom")

    v_dir = tk.StringVar(value=opts["dir"] or installed_dir() or DEFAULT_DIR)
    v_desktop = tk.BooleanVar(value=True)
    v_launch = tk.BooleanVar(value=True)

    def clear():
        for w in list(body.winfo_children()) + list(foot.winfo_children()):
            w.destroy()

    def page_welcome():
        clear()
        tk.Label(body, text=f"{APP} をインストールします", font=("Yu Gothic UI", 12, "bold")).pack(anchor="w")
        msg = ("地図の上で範囲を選ぶだけで、TM3D の 3D 地図（.tm3d）を作るソフトです。\n"
               "建物・道路・木は OpenStreetMap、地形と写真は国土地理院、\n"
               "建物の詳しい形は PLATEAU（国土交通省）から作ります。\n"
               "太陽・月・星の空と、ガラスや水面の映り込みも地図に設定できます。\n\n"
               "・管理者権限は不要です（このユーザーだけにインストール）\n"
               "・地図を作るときはインターネットにつなぎます\n"
               "・できた地図は「ドキュメント\\TM3D 地図」に保存し、\n"
               "　TM3D Viewer 3.14 以降の「自分の地図」に並びます\n")
        if not installed_dir(VIEWER_KEY):
            msg += "　（TM3D Viewer はまだ入っていません。あとから入れても使えます）\n"
        upd = installed_dir()
        if upd:
            msg += f"\nすでにインストールされています。上書きして更新します:\n{upd}\n"
        tk.Label(body, text=msg, justify="left").pack(anchor="w", pady=(8, 0))
        ttk.Button(foot, text="キャンセル", command=root.destroy).pack(side="right")
        ttk.Button(foot, text="次へ >", command=page_options).pack(side="right", padx=8)

    def page_options():
        clear()
        tk.Label(body, text="インストール先", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w")
        row = tk.Frame(body)
        row.pack(fill="x", pady=(4, 12))
        ttk.Entry(row, textvariable=v_dir).pack(side="left", fill="x", expand=True)

        def browse():
            p = filedialog.askdirectory(initialdir=os.path.dirname(v_dir.get()))
            if p:
                v_dir.set(os.path.join(os.path.normpath(p), "TM3D Map Maker"))
        ttk.Button(row, text="参照…", command=browse).pack(side="left", padx=(6, 0))
        tk.Label(body, text="オプション", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w")
        ttk.Checkbutton(body, text="デスクトップにショートカットを作る", variable=v_desktop).pack(anchor="w", pady=2)
        tk.Label(body, text=f"必要なディスク容量: 約 {total / 1e6:.0f} MB"
                            "（地図を作ると、取得したデータがドキュメントにたまります）",
                 fg="#555", wraplength=540, justify="left").pack(anchor="w", pady=(14, 0))
        ttk.Button(foot, text="キャンセル", command=root.destroy).pack(side="right")
        ttk.Button(foot, text="インストール", command=start).pack(side="right", padx=8)
        ttk.Button(foot, text="< 戻る", command=page_welcome).pack(side="right")

    def start():
        d = v_dir.get().strip()
        if not d or not os.path.isabs(d):
            messagebox.showerror(APP, "インストール先のフォルダを正しく指定してください。")
            return
        try:
            os.makedirs(d, exist_ok=True)
            t = os.path.join(d, ".write_test")
            open(t, "w").close()
            os.remove(t)
        except OSError as e:
            messagebox.showerror(APP, f"このフォルダには書き込めません:\n{d}\n\n{e}")
            return
        clear()
        tk.Label(body, text="インストールしています…", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w")
        bar = ttk.Progressbar(body, length=540, mode="determinate", maximum=1000)
        bar.pack(pady=(18, 6))
        msg = tk.Label(body, text="", fg="#555", anchor="w", width=68)
        msg.pack(anchor="w")
        q = queue.Queue()
        o = dict(opts, dir=d, desktop=v_desktop.get())

        def work():
            try:
                install(o, lambda f, m: q.put(("p", f, m)))
                q.put(("done", None, None))
            except Exception as e:  # noqa: BLE001
                q.put(("err", None, str(e)))

        def poll():
            last = None
            try:
                while True:
                    last = q.get_nowait()
                    if last[0] == "p":
                        bar["value"] = last[1] * 1000
                        msg.config(text=last[2][:72])
                    else:
                        break
            except queue.Empty:
                pass
            if last and last[0] == "done":
                page_done(d)
            elif last and last[0] == "err":
                messagebox.showerror(APP, f"インストールに失敗しました:\n{last[2]}")
                root.destroy()
            else:
                root.after(60, poll)
        threading.Thread(target=work, daemon=True).start()
        poll()

    def finish(d):
        exe = os.path.join(d, "app", EXE)
        if v_launch.get() and os.path.exists(exe):
            subprocess.Popen([exe], cwd=d, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        root.destroy()

    def page_done(d):
        clear()
        tk.Label(body, text="インストールが完了しました", font=("Yu Gothic UI", 12, "bold")).pack(anchor="w")
        tk.Label(body, text="\n使い方\n"
                            "1. 地名で探すか、地図を右ドラッグで動かして場所を出す\n"
                            "2. 左ドラッグで範囲を囲み、「この範囲の PLATEAU を探す」を押す\n"
                            "3. 名前とファイル名を入れて「地図を作る」\n"
                            "4. できた地図は TM3D Viewer の「空と光」で、夕焼けや星空も見られます\n\n"
                            f"インストール先: {d}\n"
                            "作った地図: ドキュメント\\TM3D 地図（TM3D Viewer の「自分の地図」）\n"
                            "アンインストールは「設定 > アプリ > インストールされているアプリ」から行えます。",
                 justify="left", wraplength=550).pack(anchor="w")
        ttk.Checkbutton(body, text=f"{APP} を起動する", variable=v_launch).pack(anchor="w", pady=(12, 0))
        b = ttk.Button(foot, text="完了", command=lambda: finish(d))
        b.pack(side="right")
        b.focus_set()

    page_welcome()
    root.mainloop()


def main():
    opts = args()
    if opts["uninstall"]:
        if opts["temp_dir"] is None:
            d = installed_dir() or os.path.dirname(SELF)
            if not opts["silent"]:
                r = ctypes.windll.user32.MessageBoxW(
                    None, f"{APP} をアンインストールしますか？\n\n{d}\n\n"
                          "作った地図（ドキュメント\\TM3D 地図）と地域定義（ドキュメント\\TM3D 地図作成）は消しません。",
                    f"{APP} のアンインストール", 0x24)
                if r != 6:
                    return
            if getattr(sys, "frozen", False):
                relaunch_from_temp(d, opts["silent"])
            else:
                uninstall(d)
            return
        uninstall(opts["temp_dir"])
        if not opts["silent"]:
            ctypes.windll.user32.MessageBoxW(None, f"{APP} をアンインストールしました。", APP, 0x40)
        schedule_self_delete()
        return
    if opts["silent"]:
        opts["dir"] = os.path.abspath((opts["dir"] or installed_dir() or DEFAULT_DIR).strip().strip('"'))
        try:
            install(opts)
        except Exception:  # noqa: BLE001  無人インストールでは窓を出さず、ログに書いて終了コード 1 で終わる
            import traceback
            with open(os.path.join(os.environ.get("TEMP", "."), "TM3D_MapMaker_Setup.log"), "a", encoding="utf-8") as f:
                f.write(traceback.format_exc())
            sys.exit(1)
        return
    run_gui_install(opts)


if __name__ == "__main__":
    main()
