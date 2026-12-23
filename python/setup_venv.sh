#!/bin/bash
# .venv を Python 3.13 (以上) で用意し、必要なパッケージを入れる。run_mac.sh と build_mac.sh が呼ぶ。
# もう用意できていれば何もしない。古い Python の .venv や、途中で失敗したものは作り直す。
set -e
cd "$(dirname "$0")"
PYTHON=""
VERSION_OK='import sys; sys.exit(sys.version_info < (3, 13))'
PACKAGES_OK='import sys, importlib.util as u; sys.exit(not all(map(u.find_spec, ("PySide6", "av", "numpy"))))'
if [ -x .venv/bin/python ] && .venv/bin/python -c "$VERSION_OK" 2>/dev/null; then
  .venv/bin/python -c "$PACKAGES_OK" && exit 0
else
  # Finder などから起動すると PATH に入っていないことがあるので、よくある置き場所も見る
  for found in python3.13 "$HOME/.local/bin/python3.13" /opt/homebrew/bin/python3.13 /usr/local/bin/python3.13 python3; do
    if "$found" -c "$VERSION_OK" 2>/dev/null; then PYTHON="$found"; break; fi
  done
  if [ -z "$PYTHON" ]; then
    echo "Python 3.13 以上が必要です (https://www.python.org/downloads/ か、uv python install 3.13)" >&2
    exit 1
  fi
  echo "$("$PYTHON" --version) で .venv を用意しています..."
  "$PYTHON" -m venv --clear .venv
fi
.venv/bin/python -m pip install -r requirements.txt
