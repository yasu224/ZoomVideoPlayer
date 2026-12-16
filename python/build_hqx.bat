@echo off
chcp 65001 >nul
rem HQX の書き出しの速い版 (hqx\zvp_hqx.dll) をビルドする。Windows 用。
rem 使い方: build_hqx.bat
rem   Visual Studio (または Build Tools) の「C++ によるデスクトップ開発」が要る (cl を使う)。
rem   無くてもアプリは動く (HQX の書き出しは numpy 版で行う。とても遅い)
setlocal
cd /d "%~dp0"

rem Visual Studio の 64bit のビルド環境を読み込む (すでに読み込んであればそのまま使う)
where cl >nul 2>nul
if not errorlevel 1 goto :have_cl
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :no_vs
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%I"
if not defined VSDIR goto :no_vs
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || goto :error
:have_cl

set "GEN=%~dp0build\hqx"
if not exist "%GEN%" mkdir "%GEN%"
rem /MT: C の実行時ライブラリを DLL に組み込む
cl /nologo /O2 /MT /LD /utf-8 /DNDEBUG hqx\hqx_enc.c /Fo"%GEN%\\" /Fe"hqx\zvp_hqx.dll" || goto :error
echo.
echo ビルド完了: %~dp0hqx\zvp_hqx.dll
exit /b 0
:no_vs
echo Visual Studio (C++ のビルドツール) が見つかりません。HQX の書き出しは numpy 版で行います。
exit /b 1
:error
echo ビルドに失敗しました。
exit /b 1
