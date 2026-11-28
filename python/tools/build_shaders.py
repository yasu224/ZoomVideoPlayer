"""assets/shaders の GLSL を、Qt の描画 (QRhi) が読める .qsb に変換する: .venv/bin/python tools/build_shaders.py
(Windows は .venv\\Scripts\\python.exe tools\\build_shaders.py)

.qsb には Metal (macOS)・Direct3D (Windows)・OpenGL 用の形をまとめて入れる。出来上がった .qsb も
リポジトリに入れておくので、シェーダーを書き換えたときだけ実行すればよい。
変換には PySide6 に付いている pyside6-qsb (Qt の qsb) を使う。
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHADERS = os.path.join(HERE, "..", "assets", "shaders")
# GLSL は QRhi の OpenGL 描画で使うとき用。120 は OpenGL 2.1 (macOS で OpenGL を選ぶと Qt Quick はこの
# 文脈を作る。Windows でも Direct3D が使えず OpenGL に落ちたとき古い文脈のことがある)、150 は 3.2 以降、
# 100 es / 300 es は OpenGL ES。HLSL 5.0 は Direct3D 11 / 12、MSL 1.2 は Metal
TARGETS = ["--glsl", "100 es,120,150,300 es", "--hlsl", "50", "--msl", "12"]


def qsb_command():
    exe = shutil.which("pyside6-qsb", path=os.path.dirname(sys.executable)) or shutil.which("pyside6-qsb")
    if exe is None:
        sys.exit("pyside6-qsb が見つかりません (PySide6 を入れた環境の Python で実行してください)")
    return exe


def main():
    exe = qsb_command()
    names = sorted(n for n in os.listdir(SHADERS) if n.endswith((".vert", ".frag")))
    for name in names:
        src = os.path.join(SHADERS, name)
        subprocess.run([exe, *TARGETS, "-o", src + ".qsb", src], check=True)
        print("作成:", name + ".qsb")


if __name__ == "__main__":
    main()
