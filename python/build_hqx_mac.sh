#!/bin/bash
# HQX の書き出しの速い版 (hqx/libzvp_hqx.dylib) をビルドする。
# 使い方: bash build_hqx_mac.sh   (Xcode か Command Line Tools の clang が要る)
# 無くてもアプリは動く (HQX の書き出しは numpy 版で行う。1080p で 1 コマ 0.2 秒ほどかかり、とても遅い)
set -e
cd "$(dirname "$0")"
clang -O3 -dynamiclib -fvisibility=hidden -arch arm64 -arch x86_64 -mmacosx-version-min=11.0 \
  hqx/hqx_enc.c -o hqx/libzvp_hqx.dylib
echo "ビルド完了: $(pwd)/hqx/libzvp_hqx.dylib"
