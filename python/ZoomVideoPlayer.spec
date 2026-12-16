# PyInstaller 設定。ビルドは build.bat (Windows) / build_mac.sh (macOS) から行う。
# 使わない Qt 部品 (PDF / ソフトウェア OpenGL / 翻訳 / 画像プラグイン) を外して、
# 配布サイズと起動時間を減らしている。Qt Quick (と、それが使う QML) は GPU 描画で使うので残す。
# GPU 描画 (Metal / Direct3D) が使えない PC では、アプリが自動で CPU 描画に切り替える。
# macOS では ZoomVideoPlayer.app を作る (Finder の「このアプリケーションで開く」にも対応)。
import os
import re
import sys

MAC = sys.platform == "darwin"
# 環境変数 ZVP_ONEFILE=1 (build_onefile.bat) なら、exe 1 本にまとめる (dist\ZoomVideoPlayer.exe)。
# 起動のたびに中身を一時フォルダへ展開するので、フォルダ形式より起動が数秒遅い。macOS は .app のまま
ONEFILE = os.environ.get("ZVP_ONEFILE") == "1" and not MAC

# 名前に含まれていたら外すファイル (パスは小文字・/ 区切りで比較する)
DROP = [
    "opengl32sw.dll",
    "/translations/",
    "/plugins/imageformats/",
    "/plugins/iconengines/",
    "/plugins/generic/",
    "/plugins/networkinformation/",
    "/plugins/tls/",
    "/plugins/platforminputcontexts/",
    "/plugins/qmltooling/",
    "/platforms/qdirect2d", "/platforms/qminimal", "/platforms/qoffscreen",
    "/platforms/libqminimal", "/platforms/libqoffscreen",
    "/qt/qml/", "/qml/",            # QML の部品 (このアプリは QML を読まない)
    "libcrypto", "libssl",
]
# 入れる Qt のライブラリ。PySide6 の Qt Quick のフックは QML の部品 (Quick 3D・Controls など) まで
# 集めて 300MB を超えるので、使う部品とそれが使うものだけにする。QtQuick は QtQml を、QtQml は
# QtNetwork を使う。Windows は Qt6Quick.dll、macOS は QtQuick.framework の名前で比べる
QT_KEEP = {"core", "gui", "widgets", "svg", "quick", "qml", "qmlmeta", "qmlmodels", "qmlworkerscript",
           "network", "opengl", "dbus"}
QT_LIB = re.compile(r"(?:^|[/|])qt6?([a-z0-9]+)(?:\.framework|\.dll|\.abi3\.so|\.pyd|d?\.dll)")


def keep(entry):
    name = (entry[0] + "|" + entry[1]).replace("\\", "/").lower()
    if any(d in name for d in DROP):
        return False
    m = QT_LIB.search(name)
    return m is None or m.group(1) in QT_KEEP


# SDI 出力用のライブラリ (build_sdi_mac.sh / build_sdi.bat で作ったもの) があれば一緒に入れる
SDI_LIB = os.path.join("sdi", "libzvp_decklink.dylib" if MAC else "zvp_decklink.dll")
SDI_BINARIES = [(SDI_LIB, "sdi")] if os.path.exists(SDI_LIB) else []
# macOS のカメラを AVFoundation で直接読むライブラリ (build_cam_mac.sh で作ったもの) があれば一緒に入れる
CAM_LIB = os.path.join("cam", "libzvp_avcam.dylib")
if MAC and os.path.exists(CAM_LIB):
    SDI_BINARIES.append((CAM_LIB, "cam"))
# HQX の書き出しの速い版 (build_hqx_mac.sh / build_hqx.bat で作ったもの) があれば一緒に入れる。無ければ numpy 版で書く
HQX_LIB = os.path.join("hqx", "libzvp_hqx.dylib" if MAC else "zvp_hqx.dll")
if os.path.exists(HQX_LIB):
    SDI_BINARIES.append((HQX_LIB, "hqx"))

a = Analysis(
    ["zoom_player.py"],
    pathex=["."],
    binaries=SDI_BINARIES,
    # MARY のロゴ (画面に描く) と、GPU 描画のシェーダー (tools/build_shaders.py で作った .qsb)。
    # アイコンのファイルは下の EXE / BUNDLE で使う
    datas=[(os.path.join("assets", "mary.svg"), "assets"),
           (os.path.join("assets", "shaders", "*.qsb"), os.path.join("assets", "shaders"))],
    excludes=["tkinter"],
    # HQX の書き出し (player_export) は使うときに読み込むので明示する
    hiddenimports=["hqx_enc", "hqx_tables"],      # PySide6.QtQuick は Python 側でも QtNetwork・QtQml を読み込むので外さない
    noarchive=False,
)
a.binaries = [b for b in a.binaries if keep(b)]
a.datas = [d for d in a.datas if keep(d)]

pyz = PYZ(a.pure)
ICON = os.path.join("assets", "mary.ico")         # tools/make_icon.py で作ったもの
if ONEFILE:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="ZoomVideoPlayer",
              console=False, upx=False, icon=ICON)
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ZoomVideoPlayer",
              console=False, upx=False, icon=ICON)
    coll = COLLECT(exe, a.binaries, a.datas, name="ZoomVideoPlayer", upx=False)

if MAC:
    app = BUNDLE(
        coll,
        name="ZoomVideoPlayer.app",
        icon=os.path.join("assets", "mary.icns"),
        bundle_identifier="local.zoomvideoplayer",
        info_plist={
            "CFBundleName": "Zoom Video Player",
            "CFBundleDisplayName": "Zoom Video Player",
            "NSHighResolutionCapable": True,
            # 映像入力でカメラ (HDMI / SDI のキャプチャー機器を含む) を使う。書いていないと、
            # カメラを開いたところで macOS がアプリを止める
            "NSCameraUsageDescription": "カメラやキャプチャー機器の映像を表示・録画するために使います。",
            # macOS のリアクション (手のジェスチャーで風船などを映像に重ねる) を既定で切る。入ったままだと
            # 手の検出がアプリの中で毎コマ動いて CPU を使い、映像にエフェクトが重なることもある
            "NSCameraReactionEffectGesturesEnabledDefault": False,
            # Finder で動画を右クリック →「このアプリケーションで開く」に出す
            "CFBundleDocumentTypes": [{
                "CFBundleTypeName": "Video",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["public.movie"],
                # MXF などシステムが動画と見なさない形式は拡張子で受ける
                "CFBundleTypeExtensions": ["mp4", "mov", "m4v", "mkv", "avi", "mxf", "mts", "m2ts", "ts", "webm"],
            }],
        },
    )
