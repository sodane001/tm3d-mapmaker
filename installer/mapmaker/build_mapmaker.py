"""TM3D 地図作成のインストーラーを作る。

    python installer/mapmaker/build_mapmaker.py   → dist/mapmaker/v<版>/TM3D_MapMaker_Setup_<版>.exe

1. アイコンを描く（TM3D のアイコンに、範囲を囲む青い枠の札を付ける）
2. 地図作成ソフト（TM3D Map Maker.exe）とアンインストーラー（uninstall.exe）を PyInstaller で作る
   地図作成ソフトには tools/make_map.py・bake_surface.py・bake_views.py を内蔵し、
   「TM3D Map Maker.exe --run make_map …」で動かす（Python のない PC でも地図を作れる）
3. 説明（README.md・docs/TM3D_SPEC.md）と一緒に payload.zip にまとめる
4. payload.zip を内蔵したセットアップ（1 ファイルの exe）を作る
版は tools/map_maker_gui.py の APP_VERSION。
"""
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))     # installer/mapmaker
ROOT = os.path.dirname(os.path.dirname(HERE))        # プロジェクトの一番上
B = os.path.join(ROOT, "build", "mapmaker_installer")
sys.path.insert(0, os.path.join(ROOT, "installer"))
import make_icon  # noqa: E402

with open(os.path.join(ROOT, "tools", "map_maker_gui.py"), encoding="utf-8") as _f:
    VERSION = re.search(r'^APP_VERSION = "([^"]+)"', _f.read(), re.M).group(1)

LICENSE = """TM3D 地図作成

作った地図には、使ったデータの出典の表示が必要です（地図ファイルに自動で書き込み、TM3D Viewer が表示します）。
配るときや、画像・動画に使うときも出典を消さないでください。

- 建物・道路・名称など: © OpenStreetMap contributors（ODbL 1.0）
  https://www.openstreetmap.org/copyright
- 建物の 3D モデル・道路の敷地・土地利用: 国土交通省 Project PLATEAU 3D 都市モデル（CC BY 4.0）
  https://www.mlit.go.jp/plateau/
- 標高・航空写真・地図: 国土地理院（標高タイル・シームレス空中写真・地理院タイル）
  https://maps.gsi.go.jp/development/ichiran.html
- 地名の検索・市区町村の判定: 国土地理院（住所検索・逆ジオコーダー）

OpenStreetMap・国土地理院・PLATEAU のサーバーに負荷をかけないよう、取得したデータは
ドキュメント\\TM3D 地図作成\\data\\cache に保存し、2 回目からは再利用します。
地面の塗り分け、屋根・窓・看板・車などは、上記のデータから自動で生成したもので、実際とは異なります。
"""


def draw_icon(n=256):
    from PIL import ImageDraw
    im = make_icon.draw(n)
    s = n / 256
    d = ImageDraw.Draw(im)
    # 右上に「範囲を囲む」札（青い点線の四角と角の取っ手）
    d.rounded_rectangle([140 * s, 26 * s, 240 * s, 112 * s], radius=18 * s, fill=(23, 50, 74, 255))
    d.rounded_rectangle([146 * s, 32 * s, 234 * s, 106 * s], radius=14 * s, fill=(240, 246, 252, 255))
    x0, y0, x1, y1 = 164 * s, 46 * s, 216 * s, 92 * s
    blue = (30, 136, 229, 255)
    for k in range(6):          # 点線
        t0, t1 = k / 6, (k + 0.6) / 6
        d.line([x0 + (x1 - x0) * t0, y0, x0 + (x1 - x0) * t1, y0], fill=blue, width=int(5 * s))
        d.line([x0 + (x1 - x0) * t0, y1, x0 + (x1 - x0) * t1, y1], fill=blue, width=int(5 * s))
        d.line([x0, y0 + (y1 - y0) * t0, x0, y0 + (y1 - y0) * t1], fill=blue, width=int(5 * s))
        d.line([x1, y0 + (y1 - y0) * t0, x1, y0 + (y1 - y0) * t1], fill=blue, width=int(5 * s))
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        d.rectangle([cx - 6 * s, cy - 6 * s, cx + 6 * s, cy + 6 * s], fill=(255, 255, 255, 255), outline=blue,
                    width=int(3 * s))
    return im


def pyinstaller(*a):
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
                    "--workpath", os.path.join(B, "work"), "--specpath", os.path.join(B, "spec"), *a], check=True)


def main():
    shutil.rmtree(B, ignore_errors=True)
    os.makedirs(B)
    ico = os.path.join(B, "tm3d_mapmaker.ico")
    big = draw_icon(256)
    big.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    big.resize((52, 52)).save(os.path.join(B, "tm3d_mapmaker_64.png"))
    with open(os.path.join(B, "version.txt"), "w", encoding="utf-8") as f:
        f.write(VERSION)
    tools = os.path.join(ROOT, "tools")

    print(f"[1/3] 地図作成ソフトとアンインストーラー（版 {VERSION}）")
    hidden = []
    for m in ("ui", "make_map", "bake_surface", "bake_views", "glcontext", "glcontext.wgl", "moderngl", "DracoPy"):
        hidden += ["--hidden-import", m]
    pyinstaller("--onedir", "--windowed", "--name", "TM3D Map Maker", "--icon", ico,
                "--paths", tools, "--paths", os.path.join(ROOT, "native"), *hidden,
                "--add-data", f"{ico};.",
                "--exclude-module", "tkinter", "--exclude-module", "matplotlib", "--exclude-module", "scipy",
                "--exclude-module", "torch", "--exclude-module", "pandas", "--exclude-module", "IPython",
                "--distpath", os.path.join(B, "app"), os.path.join(tools, "map_maker_gui.py"))
    pyinstaller("--onefile", "--windowed", "--name", "uninstall", "--icon", ico,
                "--add-data", f"{os.path.join(B, 'version.txt')};.",
                "--distpath", os.path.join(B, "uninst"), os.path.join(HERE, "mapmaker_setup.py"))

    print("[2/3] payload.zip")
    payload = os.path.join(B, "payload.zip")
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        app = os.path.join(B, "app", "TM3D Map Maker")
        for r, _, fs in os.walk(app):
            for f in fs:
                p = os.path.join(r, f)
                z.write(p, "app/" + os.path.relpath(p, app).replace(os.sep, "/"))
        z.write(os.path.join(ROOT, "docs", "TM3D_SPEC.md"), "docs/TM3D_SPEC.md")
        z.write(os.path.join(ROOT, "README.md"), "docs/README.md")
        z.write(ico, "tm3d_mapmaker.ico")
        z.write(os.path.join(B, "uninst", "uninstall.exe"), "uninstall.exe")
        z.writestr("LICENSE.txt", LICENSE)

    print("[3/3] セットアップ")
    out = os.path.join(ROOT, "dist", "mapmaker", f"v{VERSION}")
    os.makedirs(out, exist_ok=True)
    pyinstaller("--onefile", "--windowed", "--name", f"TM3D_MapMaker_Setup_{VERSION}", "--icon", ico,
                "--add-data", f"{payload};.", "--add-data", f"{ico};.",
                "--add-data", f"{os.path.join(B, 'tm3d_mapmaker_64.png')};.",
                "--add-data", f"{os.path.join(B, 'version.txt')};.",
                "--distpath", out, os.path.join(HERE, "mapmaker_setup.py"))
    exe = os.path.join(out, f"TM3D_MapMaker_Setup_{VERSION}.exe")
    print(f"→ {exe} ({os.path.getsize(exe) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
