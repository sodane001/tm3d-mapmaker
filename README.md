# TM3D 地図作成 — `.tm3d` の 3D 地図を作るソフト

国土交通省 PLATEAU・OpenStreetMap・国土地理院のオープンデータから、独自形式 **`.tm3d`** の 3D 地図を作るソフトです。地図の上で範囲を選ぶ画面（`tools/map_maker_gui.py`）と、地図を生成するスクリプト（`tools/make_map.py` ほか）が入っています。

作った地図は、別のリポジトリ **[sodane001/tm3d](https://github.com/sodane001/tm3d)** の TM3D Viewer で見られます。`.tm3d` 形式の仕様は [docs/TM3D_SPEC.md](docs/TM3D_SPEC.md) です。

> **このリポジトリについて**: ソースコード・仕様書・地域定義（`regions/`）だけを置いています。生成済みの地図（`.tm3d`）、インストーラーなどのビルド結果（`dist/`・`build/`）、ダウンロードしたデータ（`data/`）は入っていません。
> 札幌・広島の名所を作り込むモジュール（`landmarks.py`・`sapporo.py`・`hiroshima.py`）と、それを使う札幌の街路モジュール（`sapporo_*.py`）も入っていません。無いときは、その作り込みを飛ばして PLATEAU / OpenStreetMap の形のまま地図を作ります（地域定義の `landmarks`・`sapporo_detail`・`sapporo_streets` は無視されます）。

## 画面で地図を作る


`TM3D Map Maker.bat`（`python tools/map_maker_gui.py`）で、地図の上で範囲を選んで `.tm3d` を作れます。

1. 地名・住所で探すか、地図を右ドラッグで動かして場所を出す（背景は国土地理院の標準地図・航空写真）
2. 左ドラッグで範囲を囲む（角で大きさ、内側で位置を変えられる。2 km 四方くらいまでがおすすめ）
3. 「この範囲の PLATEAU を探す」で、範囲の市区町村の建物 LOD2・周りの LOD1・道路・土地利用の URL を PLATEAU のカタログから自動で入れる（ない地域は OpenStreetMap の建物）
4. 名前とファイル名を入れて「地図を作る」。`regions/<ファイル名>.json` を書き、`make_map.py` → `bake_surface.py` → `bake_views.py` を続けて実行し、できたらビューアで開く

今ある地域定義を開いて、範囲や設定を変えて作り直すこともできます（画面にない項目はそのまま残ります）。

**インストーラー**: `python installer/mapmaker/build_mapmaker.py` で `dist/mapmaker/v<版>/TM3D_MapMaker_Setup_<版>.exe` を作ります。Python のない PC でも地図を作れます（地図の生成・光の焼き込みも EXE に内蔵）。作った地図は TM3D Viewer と共通の「ドキュメント\TM3D 地図」、地域定義と取得したデータは「ドキュメント\TM3D 地図作成」に置き、どちらもアンインストールしても消しません。

### 自分の地図（TM3D Viewer 3.14.0・地図作成 1.1.0）

ビューアと地図作成ソフトで共通の地図フォルダー「ドキュメント\TM3D 地図」を作りました（場所の決め方は `native/tm3d_library.py`。`HKCU\Software\TM3D` の値 `MapLibrary` で変えられ、地図作成ソフトの「保存先を変える…」がこれを書きます。環境変数 `TM3D_LIBRARY` でも上書きできます）。

- 地図作成ソフトは、作った `.tm3d` をこのフォルダーに保存します（1.0.0 で「ドキュメント\TM3D 地図作成\maps」に作った地図は、起動したときにこちらへ移します）。
- ビューアのはじめの画面に「自分の地図」の欄を足し、このフォルダーの地図を新しい順に並べます。フォルダーを見張っているので、地図ができるとすぐ並びます。「地図フォルダー」ボタンとメニューの「地図フォルダーを開く」でフォルダーを開け、メニューの「この地図を『自分の地図』に入れる」で開いている地図をコピーできます。
- 地図作成ソフトがビューアを見つけられなかった問題を直しました（`インストール先\app\TM3D Viewer.exe` を見ていなかった）。インストール情報・`.tm3d` の関連付け・既定のインストール先を順に探し、見つからないときは EXE を選んで覚えさせられます。

## 光の計算を地図に焼き込む（形式 v1.2、2026-12-12）

`.tm3d` に **`SURF` チャンク**を足しました（仕様は [docs/TM3D_SPEC.md](docs/TM3D_SPEC.md) の `SURF`）。頂点ごとに、材質（粗さ・反射率・金属らしさ・雨水のたまりやすさ）と、前もって計算した光（空の見える割合・まわりの面からの照り返しの色）を持ちます。専用ビューアは次のように使います（シェーダー「リアル」以上。空の見える割合は「基本」以上）。

- **影と日かげ**: 通りの谷間・軒下・木の下・建物の足元は、空が見えにくい分だけ暗くなります。画面の隅の陰（画面に写っている物だけで計算）と違い、遠くまで、曇りの日や夜の月明かりにも効きます
- **建物への光の照り返し**: 日の当たった地面や向かいの壁の光が、その色を帯びて届きます
- **太陽の光と視線に映る光**: 材質ごとのなめらかさで、太陽の照り返しが鋭い光の点（ガラス・金属）にも、広くぼんやりした光（舗装・屋根）にもなります。見る向きによって強さが変わり、空や向かいの街並みが映ります
- **雨**: 雨水のたまりやすい面（車道・広場・陸屋根）ほど水の膜と水たまりができ、つやと映り込みが強くなります。壁や芝はしっとり暗くなるだけです

あわせて、ビューアの描き方も強くしました。

- **レンズフレア**（「リアル」以上）: 太陽が画面に入ると、レンズの中で反射した光（太陽から画面の中心へ並ぶ六角形・丸い色の像、虹色の輪、絞りの羽根の光の筋）が出ます。太陽が建物や木に隠れると消えます
- **雨の水たまり**: 水たまりを広くし、路面の色が消えて空や街並みが鏡のように映るようにしました。陸屋根の水たまりも暗く沈んで見えます
- **ガラスのビルの映り込み**: 窓ガラスや、地図の材質がガラスの面では、正面から見ても空や向かいの街並みがはっきり映り、斜めほど強くなります

地図を作り直さずに、今ある地図へ書き足せます。地図を `tools/make_map.py` で作り直したときも、あとでもう一度実行してください。

```powershell
python tools/bake_surface.py maps/hiroshima_peace_park.tm3d --region regions/hiroshima_peace_park_surface.json
```

`regions/<地域>_surface.json` で、建物名やメッシュ名ごとに材質を上書きできます（原爆ドームのれんが、テレビ塔の鉄骨など）。光の計算は GPU で行います（広島で約 20 秒）。`SURF` のない地図も、これまでどおり開けます。

### 真上から見た画像（形式 v1.3）

地図ファイルに、その範囲を真上から見た画像 3 枚（**国土地理院地図**・**航空写真**・**3D モデルを真上から描いたもの**）を入れられるようにしました（`VIEW` チャンク）。3 枚は同じ範囲・同じ画素の格子なので、そのまま重ねて見比べられます。広島と札幌の地図に入れてあります。`bake_surface.py` のあとに実行してください（国土地理院のタイルは `data/cache/` に保存し、2 回目からは再利用します）。

```powershell
python tools/bake_views.py maps/hiroshima_peace_park.tm3d
```

3D の表示には使わないので、どの版のビューアでもこれまでどおり開けます。

## 地図を作り直す・他の地域を作る

```powershell
python tools/make_map.py regions/shibuya_scramble.json
```

```powershell
python tools/tm3d.py info maps/shibuya_scramble.tm3d
```


他の場所（例: 新宿駅東口）を作るには `regions/shibuya_scramble.json` をコピーして（区をまたぐ場合は `plateau_bldg_tileset` に URL を配列で複数指定可）
`origin`（中心の緯度経度）・`osm_bbox`（西経度, 南緯度, 東経度, 北緯度）・`output` を書き換えて実行します。
広い範囲は自動で分割して取得します（札幌は約 3.8 × 5.0 km）。地図の外側の道路や緑地は Overpass API から取得し、取れないときは緑地だけを塗り分けます。

必要なもの: Python 3.10 以上、`numpy`、`Pillow`、`opencv-python-headless`（道路の読み取り）、`DracoPy`（PLATEAU を使う場合）。

```powershell
python -m pip install --user numpy Pillow opencv-python-headless DracoPy
```

道路の幅と歩道を測量データに合わせるには、地域定義に `plateau_tran_mvt`（PLATEAU の道路 LOD1 のベクトルタイルの URL、`{z}/{x}/{y}.mvt` で終わるもの）を、
青空駐車場などの土地利用を反映するには `plateau_luse_mvt`（土地利用のベクトルタイルの URL）を書きます（`regions/sapporo_station.json` が例）。
URL は下のデータカタログ API で、種類が `tran`・`luse`、形式が MVT のものを探します。書かなければ、従来どおり OpenStreetMap の中心線と車線数から幅を推定します。

道路の読み取りを止めたいときは、地域定義に `"road_vision": false` を書きます。

他の市区町村の PLATEAU データの URL は、PLATEAU データカタログ API
（`https://api.plateau.reearth.io/datacatalog/plateau-datasets`）で `bldg_lod2` を探して `plateau_bldg_tileset` に設定します。
設定しなければ OpenStreetMap から建物を作ります（写真テクスチャなし）。

## データソースとライセンス

| データ | 提供元 | 条件 |
|--------|--------|------|
| 建物（LOD2 形状・写真テクスチャ・属性） | 国土交通省 PLATEAU 3D 都市モデル（渋谷区 2025 年度） | CC BY 4.0。出典表示が必要 |
| 道路、横断歩道、樹木、名称・POI | OpenStreetMap | © OpenStreetMap contributors, ODbL。出典表示が必要 |
| 道路の敷地の形（LOD1）、土地利用（札幌、3.2 から） | 国土交通省 PLATEAU 3D 都市モデル（札幌市 2020 年度） | CC BY 4.0。出典表示が必要 |
| 標高（5m / 10m メッシュ）、航空写真（3.0 では緑地・樹木・車の位置の読み取りだけに使い、表示はしません） | 国土地理院（地理院タイル） | 出典「国土地理院」の表示が必要 |

ビューアの画面下部に出典を常時表示しています。生成した `.tm3d` を配布する場合も出典表示を残してください。

**Google Earth / ストリートビューは使っていません。** Google マップ・Earth の利用規約は、画像や 3D データを
取り出して別の用途に使うこと（スクレイピングや 3D モデル化）を禁止しているためです。代わりに上記のオープンデータを使っています。

## フォルダ構成

| パス | 内容 |
|------|------|
| `tools/map_maker_gui.py` | 地図作成の画面（`TM3D Map Maker.bat` で起動） |
| `tools/make_map.py` | 地図データを取得して `.tm3d` を生成 |
| `tools/bake_surface.py`・`bake_indirect.py` | 地図に材質と光（`SURF`, 形式 v1.2）を書き足す。地域ごとの材質は `regions/<地域>_surface.json` |
| `tools/bake_views.py` | 地図に、範囲を真上から見た画像 3 枚（`VIEW`, 形式 v1.3）を書き足す |
| `tools/buildings.py` | 箱の建物に屋根・パラペット・塔屋・屋上設備・ベランダを付けて作り直す |
| `tools/ground.py` | 地面のモデル（材質ごとの塗り分け画像）を作る |
| `tools/models.py` | 木・車・信号機・街灯・噴水の形を作る |
| `tools/streets.py` | 車道・歩道・車線・信号機・駐車ます・軌道・ベンチを作る |
| `tools/signs.py` | 店名から看板を作る |
| `tools/outskirts.py` | 地図の外側（周辺）の建物を軽い立体で作る |
| `tools/facade.py`・`facade_detail.py` | 建物の写真から壁の色・窓の有無を読み取り、窓を描くモデルに作り直す |
| `tools/plateau.py` | PLATEAU 3D Tiles（b3dm / Draco / WebP）の読み込み |
| `tools/mvt.py`・`survey.py` | PLATEAU の道路・土地利用のベクトルタイルの読み込み |
| `tools/terrain.py` | 国土地理院の標高タイルから地形を生成 |
| `tools/road_vision.py` | 航空写真の道路から車・路面標示・横断歩道を読み取る |
| `tools/earcut.py` | 屋根の三角形分割 |
| `tools/tm3d.py` | `.tm3d` の読み書きライブラリ（ビューアと共通） |
| `native/tm3d_library.py`・`native/ui.py` | ビューアと共通の「自分の地図」フォルダーと画面の部品 |
| `regions/*.json` | 生成する地域の定義 |
| `installer/mapmaker/` | インストーラーを作るスクリプト（`python installer/mapmaker/build_mapmaker.py`） |
