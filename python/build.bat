@echo off
chcp 65001 >nul
rem Zoom Video Player をビルドする。出来上がりは dist\ZoomVideoPlayer\ZoomVideoPlayer.exe (フォルダ形式)。
rem exe 1 本にするときは build_onefile.bat を使う (出来上がりは dist\ZoomVideoPlayer.exe)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || goto :error
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller || goto :error
rem SDI 出力用のライブラリ。DeckLink SDK か Visual Studio が見つからなければ SDI 出力なしでビルドする
rem フォルダ付きで呼ぶ (NoDefaultCurrentDirectoryInExePath が設定されていると今のフォルダから探さないため)
call "%~dp0build_sdi.bat" || echo SDI 出力なしでビルドします
rem HQX の書き出しの速い版。Visual Studio が無ければ numpy 版で書く (とても遅い)
call "%~dp0build_hqx.bat" || echo HQX の書き出しは numpy 版で行います
".venv\Scripts\pyinstaller.exe" --noconfirm --clean --distpath dist --workpath build ZoomVideoPlayer.spec || goto :error
echo.
if "%ZVP_ONEFILE%"=="1" (
  echo ビルド完了: %~dp0dist\ZoomVideoPlayer.exe
) else (
  echo ビルド完了: %~dp0dist\ZoomVideoPlayer\ZoomVideoPlayer.exe
)
exit /b 0
:error
echo ビルドに失敗しました。
exit /b 1
