"""アプリが強制終了したり落ちたりしたとき、子プロセス (デコード・カメラ) と共有メモリが残らないことのテスト。"""
import os
import subprocess
import sys
import unittest
from fractions import Fraction

from player_core import attach_shared_memory
from player_os import IS_WIN
from tests.videos import make_video

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 画面側の代わり: 子プロセスを動かし、共有メモリの名前を出してから、後始末をせずに突然終わる
DECODER = """
import os, sys, time
from player_core import VideoSource
from player_frames import Decoder
src = VideoSource(sys.argv[1])
d = Decoder(sys.argv[1], src.pix_fmt, src.width, src.height)
if sys.argv[2] == "play":
    d.play(0.0, src.fps, (0.0, None))
    while not d.buffered():
        time.sleep(0.01)
else:
    d.started.wait(20)
print(d.shm.name, flush=True)
os._exit(1)
"""
CAMERA = """
import os, sys, time
from types import SimpleNamespace
from player_live import CameraInput
cam = CameraInput(SimpleNamespace(index=sys.argv[1], name="file", mode=None))
cam.open()
end = time.time() + 20
while not cam._shm_names and time.time() < end:
    cam._poll()
    time.sleep(0.01)
print(cam._shm_names[-1], flush=True)
os._exit(1)
"""


@unittest.skipIf(IS_WIN, "Windows では子プロセスが標準出力を引き継がず、この方法では終わったか分からない")
class OrphanTest(unittest.TestCase):
    def check(self, code, *args):
        # 子プロセスは標準出力を引き継ぐので、全部のプロセスが終わるまで communicate は返らない
        proc = subprocess.Popen([sys.executable, "-c", code, *args], cwd=HERE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.communicate()
            self.fail("アプリが終わっても、子プロセスが残っている")
        self.assertTrue(out.strip(), "子プロセスを始められなかった")
        with self.assertRaises(FileNotFoundError):       # 共有メモリも残っていない
            attach_shared_memory(out.strip())

    def test_idle_decoder_exits(self):
        self.check(DECODER, make_video(Fraction(60), 60), "idle")

    def test_playing_decoder_exits(self):
        self.check(DECODER, make_video(Fraction(60), 60), "play")

    def test_camera_exits(self):
        self.check(CAMERA, make_video(Fraction(60), 600))


if __name__ == "__main__":
    unittest.main()
