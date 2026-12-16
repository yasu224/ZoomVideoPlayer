"""開いた動画の書き出し (player_export と、画面の「書き出し」) のテスト。"""
import os
import tempfile
import time
import unittest
from fractions import Fraction
from unittest import mock

import av
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

import player_encode
import player_export
from player_export import Exporter, export_choice, export_filters, export_path, fit_size, visible_rect
from tests.videos import make_video, read_index_frame

app = QApplication.instance() or QApplication([])


def wait(sec):
    loop = QEventLoop()
    QTimer.singleShot(int(sec * 1000), loop.quit)
    loop.exec()


def read_all(path):
    """書き出した動画の (情報, 全コマ)。情報は codec / width / height / pix_fmt / rate。"""
    from types import SimpleNamespace
    with av.open(path) as c:
        s = c.streams.video[0]
        info = SimpleNamespace(codec=s.codec_context.name, width=s.width, height=s.height,
                               pix_fmt=s.codec_context.pix_fmt, rate=s.average_rate)
        return info, list(c.decode(s))


class GeometryTest(unittest.TestCase):
    def test_visible_rect_full_view(self):
        """全体表示 (画像が画面に収まっている) なら画像全体。"""
        self.assertEqual(visible_rect(0.5, 10, 0, 980, 540, 1920, 1080), (0, 0, 1920, 1080))

    def test_visible_rect_zoomed(self):
        """拡大中は見えている範囲。位置と大きさは偶数にそろえる。"""
        # 4 倍拡大で、画像の (101, 51) が画面の左上
        x, y, w, h = visible_rect(4.0, -404, -204, 800, 400, 1920, 1080)
        self.assertEqual((x, y, w, h), (100, 50, 200, 100))
        for v in (x, y, w, h):
            self.assertEqual(v % 2, 0)

    def test_fit_size(self):
        self.assertEqual(fit_size(640, 360, None), (640, 360))
        self.assertEqual(fit_size(640, 360, (1920, 1080)), (1920, 1080))     # 拡大して収める
        self.assertEqual(fit_size(400, 400, (1920, 1080)), (1080, 1080))     # 縦横比のまま
        self.assertEqual(fit_size(333, 101, (1920, 1080)), (1920, 582))      # 偶数

    def test_paths_and_kinds(self):
        filters = export_filters()
        self.assertEqual(export_choice(filters[0]), (".mov", "prores"))
        self.assertEqual(export_choice(filters[1]), (".mp4", "h264"))
        self.assertEqual(export_choice(filters[2]), (".mp4", "hevc"))
        self.assertEqual(export_path("/v/a", filters[0]), "/v/a.mov")
        self.assertEqual(export_path("/v/a.mov", filters[0]), "/v/a.mov")
        self.assertEqual(export_path("/v/a.mov", filters[1]), "/v/a.mov.mp4")   # MP4 の種類なら .mp4
        self.assertEqual(export_choice(filters[3]), (".avi", "hqx"))
        self.assertEqual(export_path("/v/a", filters[3]), "/v/a.avi")


class ExporterTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def export(self, kind, src, start, end, crop, size, ext=None, **kw):
        out = os.path.join(self.dir, f"out_{kind}{ext or ('.mov' if kind == 'prores' else '.mp4')}")
        ex = Exporter(src, out, kind, start, end, crop, size, **kw)
        ex.start()
        ex.wait(60)
        self.assertTrue(ex.finished)
        self.assertIsNone(ex.error)
        return ex, out

    def test_range_is_exact_in_each_format(self):
        """A-B 区間のコマ (両端を含む) を、過不足なく順に書き出す。fps は元のまま。"""
        src = make_video(Fraction(120), 300, gop=60)
        for kind, codec in (("prores", "prores"), ("h264", "h264"), ("hevc", "hevc")):
            if not player_encode.encoder_candidates(kind):
                continue
            with self.subTest(kind=kind):
                ex, out = self.export(kind, src, 70 / 120, 149 / 120, (0, 0, 320, 180), (320, 180))
                s, frames = read_all(out)
                self.assertEqual(s.codec, codec)
                self.assertEqual(len(frames), 80)
                self.assertEqual(ex.done, ex.total)
                self.assertEqual([read_index_frame(f) for f in (frames[0], frames[1], frames[-1])], [70, 71, 149])
                self.assertEqual(s.rate, 120)

    def test_crop_and_scale(self):
        """拡大中の範囲を切り出し、選んだ大きさに拡大する。ピクセル表示なら最近傍で拡大する。"""
        src = make_video(Fraction(60), 60)
        # 左上の 160×90 (フレーム番号のブロックがある所) を 2 倍に
        ex, out = self.export("h264", src, 0, 20 / 60, (0, 0, 160, 90), (320, 180), pixelated=True)
        s, frames = read_all(out)
        self.assertEqual((s.width, s.height), (320, 180))
        self.assertEqual(len(frames), 21)
        # ブロックは 2 倍の 32 画素になる。読む位置を 2 倍にして番号を確かめる
        y = frames[-1].to_ndarray(format="gray")
        n = sum(1 << bit for bit in range(5) if y[16, bit * 32 + 16] > 128)
        self.assertEqual(n, 20)

    def test_keeps_10bit(self):
        """10bit の動画は、ProRes 422 HQ と HEVC で 10bit のまま書く (値も保たれる)。"""
        src = make_video(Fraction(60), 30, pix_fmt="yuv422p10le")
        for kind, fmts in (("prores", ("yuv422p10le",)), ("hevc", ("yuv420p10le", "p010le"))):
            if not player_encode.encoder_candidates(kind, ten_bit=True):
                continue
            with self.subTest(kind=kind):
                ex, out = self.export(kind, src, 0, 9 / 60, (0, 0, 320, 180), (320, 180))
                s, frames = read_all(out)
                self.assertIn(s.pix_fmt, fmts)
                plane = frames[0].reformat(format="yuv422p10le").planes[0]
                y = np.frombuffer(plane, np.uint16).reshape(s.height, plane.line_size // 2)[:, :s.width]
                # 上半分の灰色 (8bit の 100 = 10bit の 400。番号のブロックより下の行) が 10bit の値のまま残る
                self.assertLess(abs(int(np.median(y[40:80])) - 400), 3)

    def test_hqx(self):
        """HQX: A-B 区間のコマを過不足なく AVI (CHQX) に書き、10bit の値を保つ。一時ファイルは残さない。"""
        src = make_video(Fraction(120), 300, gop=60)
        ex, out = self.export("hqx", src, 70 / 120, 149 / 120, (0, 0, 320, 180), (320, 180), ext=".avi")
        s, frames = read_all(out)
        self.assertEqual((s.codec, len(frames), s.rate), ("hqx", 80, 120))
        self.assertEqual([read_index_frame(f) for f in (frames[0], frames[-1])], [70, 149])
        self.assertFalse(os.path.exists(out + ".part"))
        src10 = make_video(Fraction(60), 30, pix_fmt="yuv422p10le")
        ex, out = self.export("hqx", src10, 0, 9 / 60, (0, 0, 320, 180), (320, 180), ext=".avi")
        s, frames = read_all(out)
        plane = frames[0].reformat(format="yuv422p10le").planes[0]
        y = np.frombuffer(plane, np.uint16).reshape(s.height, plane.line_size // 2)[:, :s.width]
        self.assertLess(abs(int(np.median(y[40:80])) - 400), 3)

    def test_hqx_numpy_matches_native(self):
        """HQX の C 版と numpy 版は同じ計算 (丸めの境目で係数が 1 違うことはある)。"""
        import hqx_enc
        if hqx_enc._native() is None:
            self.skipTest("C 版をビルドしていない (build_hqx_mac.sh / build_hqx.bat)")
        rng = np.random.default_rng(1)
        y = (rng.integers(64, 940, (48, 80)) + np.arange(80) * 2).astype(np.uint16)
        cb = rng.integers(64, 960, (48, 40)).astype(np.uint16)
        cr = rng.integers(64, 960, (48, 40)).astype(np.uint16)
        a = hqx_enc.encode_yuv(y, cb, cr, 10, 2)
        b = hqx_enc.encode_planes(*(p.astype(np.float32) * 4 for p in (y, cb, cr)), 80, 48, 2)
        self.assertLess(abs(len(a) - len(b)), len(a) * 0.01)
        self.assertEqual(a[:8], b[:8])               # ヘッダ (形式・大きさ) は同じ

    def test_cancel_removes_file(self):
        """中止したら、書きかけのファイルは残さない。"""
        src = make_video(Fraction(120), 300)
        out = os.path.join(self.dir, "cancel.mov")
        ex = Exporter(src, out, "prores", 0, 299 / 120, (0, 0, 320, 180), (1920, 1080))
        ex.cancel()
        ex.start()
        ex.wait(30)
        self.assertTrue(ex.finished and ex.cancelled)
        self.assertFalse(os.path.exists(out))


class ExportFromWindowTest(unittest.TestCase):
    """画面の「書き出し」: A-B 区間の、拡大中の範囲が書き出される (保存の画面などは置き換える)。"""

    def test_exports_ab_range_of_zoomed_view(self):
        import player_gui
        src = make_video(Fraction(120), 300, gop=60)
        out = os.path.join(tempfile.mkdtemp(), "win.mp4")
        w = player_gui.MainWindow()
        w.resize(900, 600)
        w.show()
        try:
            w.load(src)
            w.seek_paused(40 / 120)
            w.set_point("A")
            w.seek_paused(59 / 120)
            w.set_point("B")
            w.view.zoom_center(2.0)
            crop = w.export_crop()
            self.assertLess(crop[2], 320)                # 拡大しているので画像より小さい
            self.assertEqual(w.export_range(), (40 / 120, 59 / 120))
            h264 = export_filters()[1]
            with mock.patch.object(QInputDialog, "getItem", return_value=(None, False)) as ask:
                ask.side_effect = lambda *a, **k: (a[3][0], True)               # 元の画素のまま
                with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(out, h264)), \
                        mock.patch.object(QMessageBox, "information") as done, \
                        mock.patch.object(QMessageBox, "warning") as warn:
                    w.export_video()
                    deadline = time.perf_counter() + 30
                    while w.exporter is not None and time.perf_counter() < deadline:
                        wait(0.05)
                    warn.assert_not_called()
                    done.assert_called_once()
            s, frames = read_all(out)
            self.assertEqual(len(frames), 20)
            self.assertEqual((s.width, s.height), crop[2:])
        finally:
            w.close()


if __name__ == "__main__":
    unittest.main()
