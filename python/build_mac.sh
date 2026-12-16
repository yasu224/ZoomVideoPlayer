#!/bin/bash
# Zoom Video Player を macOS 用にビルドする。出来上がりは dist/ZoomVideoPlayer.app
# 使い方: ターミナルでこのフォルダへ移動して  bash build_mac.sh
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt pyinstaller
# SDI 出力用のライブラリ。DeckLink SDK が見つからなければ SDI 出力なしでビルドする
bash build_sdi_mac.sh || echo "SDI 出力なしでビルドします"
# カメラを AVFoundation で直接読むライブラリ。作れなければ FFmpeg でカメラを読む (USB カメラの一部の形式が映らない)
bash build_cam_mac.sh || echo "カメラは FFmpeg で読みます"
# HQX の書き出しの速い版。作れなければ numpy 版で書く (とても遅い)
bash build_hqx_mac.sh || echo "HQX の書き出しは numpy 版で行います"
.venv/bin/pyinstaller --noconfirm --clean --distpath dist --workpath build ZoomVideoPlayer.spec
echo
echo "ビルド完了: $(pwd)/dist/ZoomVideoPlayer.app"
