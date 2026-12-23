@echo off
rem .venv を Python 3.13 (以上) で用意し、必要なパッケージを入れる。run.bat と build.bat が呼ぶ。
rem もう用意できていれば何もしない。古い Python の .venv や、途中で失敗したものは作り直す。
setlocal
cd /d "%~dp0"
set "VERSION_OK=import sys; sys.exit(sys.version_info < (3, 13))"
set "PACKAGES_OK=import sys, importlib.util as u; sys.exit(not all(map(u.find_spec, ('PySide6', 'av', 'numpy'))))"
if not exist ".venv\Scripts\python.exe" goto :create
".venv\Scripts\python.exe" -c "%VERSION_OK%" 2>nul || goto :create
".venv\Scripts\python.exe" -c "%PACKAGES_OK%" && exit /b 0
goto :packages

:create
set "PYTHON="
py -3.13 -c "%VERSION_OK%" >nul 2>nul && set "PYTHON=py -3.13"
if not defined PYTHON python -c "%VERSION_OK%" >nul 2>nul && set "PYTHON=python"
if not defined PYTHON (
  echo Python 3.13 以上が必要です。https://www.python.org/downloads/ から入れてください。
  exit /b 1
)
echo .venv を用意しています...
%PYTHON% -m venv --clear .venv || exit /b 1

:packages
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
exit /b 0
