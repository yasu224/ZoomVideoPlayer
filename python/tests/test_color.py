"""色のテスト: 色の印 (BT.709 / BT.601 / BT.2020 / なし) と RGB の動画が、GPU 描画用・CPU 描画用・書き出しの
どれでも元の色で出る。"""
import os
import tempfile
import unittest

import av
import numpy as np

from player_core import VideoSource, gpu_format, yuv_samples
from player_export import Exporter
from player_frames import make_picture
from player_view import LUMA_WEIGHTS, yuv_matrix

COLORS = [(200, 40, 40), (40, 180, 60), (50, 60, 200)]       # 全面をこの色にした動画を 1 本ずつ作る


def yuv_of(rgb, name):
    """8bit の RGB を、映像範囲の YUV に。"""
    kr, kb = LUMA_WEIGHTS[name]
    r, g, b = (c / 255 for c in rgb)
    y = kr * r + (1 - kr - kb) * g + kb * b
    return 16 + 219 * y, 128 + 112 * (b - y) / (1 - kb), 128 + 112 * (r - y) / (1 - kr)


def make_solid(path, rgb, height, name=None, colorspace=None, pix_fmt="yuv444p"):
    width = height * 16 // 9
    with av.open(path, "w") as out:
        stream = out.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = width, height, pix_fmt
        if colorspace is not None:
            stream.codec_context.colorspace, stream.codec_context.color_range = colorspace, 1
        for _ in range(3):
            if name is None:
                frame = av.VideoFrame.from_ndarray(np.full((height, width, 3), rgb, np.uint8), format="rgb24")
                frame = frame.reformat(format=pix_fmt)
            else:
                frame = av.VideoFrame(width, height, pix_fmt)
                for plane, value in zip(frame.planes, yuv_of(rgb, name)):
                    plane.update(bytes([round(value)]) * plane.buffer_size)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def shown_rgb(path, gpu):
    """最初のコマの色を、画面と同じ計算で求める。"""
    src = VideoSource(path)
    try:
        frame = src.next()
        fmt = gpu_format(src.pix_fmt) if gpu else "bgra"
        picture = make_picture(frame, 0, fmt, src.width, src.height)
    finally:
        src.close()
    if not gpu:
        return picture.data[src.height // 2, src.width // 2, 2::-1].astype(float)
    matrix, offset = yuv_matrix(src.matrix, src.full_range)
    yuv = yuv_samples(fmt, picture.w, picture.h, picture.data).mean(0)
    return (yuv - np.array(offset)) @ matrix.reshape(3, 3) * 255


class ColorTest(unittest.TestCase):
    # (説明, 高さ, 値を作る式。None なら RGB の動画, 印, 形式)
    CASES = [("BT.709", 720, "bt709", 1, "yuv444p"), ("印なし HD", 720, "bt709", None, "yuv444p"),
             ("印なし SD", 360, "bt601", None, "yuv444p"), ("BT.601 HD", 720, "bt601", 6, "yuv444p"),
             ("BT.2020", 720, "bt2020", 9, "yuv444p"),
             ("RGB HD", 720, None, None, "bgr0"), ("RGB SD", 360, None, None, "bgr0")]

    def test_colors(self):
        folder = tempfile.mkdtemp()
        for label, height, name, colorspace, pix_fmt in self.CASES:
            for i, rgb in enumerate(COLORS):
                path = os.path.join(folder, f"{label}{i}.mkv")
                make_solid(path, rgb, height, name, colorspace, pix_fmt)
                for where in ("GPU", "CPU", "書き出し"):
                    with self.subTest(label=label, rgb=rgb, where=where):
                        target = path
                        if where == "書き出し":
                            target = os.path.join(folder, "out.mov")
                            size = (height * 16 // 9, height)
                            ex = Exporter(path, target, "prores", 0, 2 / 30, (0, 0, *size), size)
                            ex.start()
                            ex.wait(30)
                            self.assertIsNone(ex.error)
                        self.assertLess(np.abs(shown_rgb(target, where != "CPU") - rgb).max(), 4)

    def test_rgb_camera_is_bt709_at_any_size(self):
        """入力は大きさによらず BT.709 として表示するので、RGB で届くカメラもそれで変換する。"""
        import player_core
        rgb = COLORS[0]
        frame = av.VideoFrame.from_ndarray(np.full((360, 640, 3), rgb, np.uint8), format="rgb24")
        dst = np.empty(player_core.frame_size("yuv420p", 640, 360), np.uint8)
        player_core.write_frame(dst, frame, "yuv420p", 640, 360, matrix="bt709")
        got = yuv_samples("yuv420p", 640, 360, dst).mean(0) * 255
        self.assertLess(np.abs(got - yuv_of(rgb, "bt709")).max(), 2)


if __name__ == "__main__":
    unittest.main()
