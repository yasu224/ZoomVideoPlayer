"""メインウィンドウの操作のテスト (画面を出さない offscreen、CPU 描画)。

表示されたコマに描かれたフレーム番号を読み、狙ったコマが出ているかを確かめる。
"""
import os
import time
import unittest
from fractions import Fraction
from unittest import mock

from PySide6.QtCore import QEventLoop, QRectF, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

import player_gui
from player_view import CpuView
from tests.videos import make_video, read_index_picture

app = QApplication.instance() or QApplication([])


def wait(sec):
    loop = QEventLoop()
    QTimer.singleShot(int(sec * 1000), loop.quit)
    loop.exec()


def shown_index(w):
    return read_index_picture(w.view.picture)


class GuiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = make_video(Fraction(120), 300, gop=60)

    def setUp(self):
        self.w = player_gui.MainWindow()
        self.w.resize(900, 600)
        self.w.show()
        self.w.load(self.path)

    def tearDown(self):
        self.w.close()

    def test_loads_first_frame(self):
        self.assertIsInstance(self.w.view, CpuView)
        self.assertEqual(shown_index(self.w), 0)
        self.assertEqual(self.w.frame_count(), 300)

    def test_step_forward_and_back_across_keyframes(self):
        """1 コマずつ進む・戻る。キーフレームをまたいでも、毎回そのコマが出る。"""
        w = self.w
        w.seek_paused(115 / 120)
        for expected in range(116, 126):
            w.step(1)
            self.assertEqual(shown_index(w), expected)
        for expected in range(124, 40, -1):          # 120, 60 のキーフレームをまたぐ
            w.step(-1)
            self.assertEqual((w.frame_index(), shown_index(w)), (expected, expected))

    def wait_backfill(self, timeout=10):
        w = self.w
        deadline = time.perf_counter() + timeout
        wait(0.1)
        while (w.backfill.busy or w.backfill_soon.isActive()) and time.perf_counter() < deadline:
            wait(0.02)

    def test_back_frames_are_ready_while_paused(self):
        """停止中は手前のコマを裏で用意しておくので、戻るコマ送りが最初の 1 回からすぐ出る。"""
        w = self.w
        w.seek_paused(200 / 120)
        self.wait_backfill()
        self.assertTrue(all(i in w.cache.items for i in range(200 - 48, 200)))
        t = time.perf_counter()
        for expected in range(199, 179, -1):
            w.step(-1)
            self.assertEqual(shown_index(w), expected)
        self.assertLess(time.perf_counter() - t, 0.2)

    def test_back_steps_keep_up(self):
        """続けて戻っても、残りが減ったら手前を足すので、キーフレームを何度またいでも正しいコマが出る。"""
        w = self.w
        w.seek_paused(290 / 120)
        self.wait_backfill()
        for expected in range(289, 100, -1):
            w.step(-1)
            self.assertEqual(shown_index(w), expected)
            app.processEvents()
        self.assertGreater(w.cache.ready_below(101), 0)

    def test_backfill_stops_while_playing(self):
        w = self.w
        self.assertTrue(w.decoder.started.wait(20))
        w.seek_paused(250 / 120)
        w.play()
        wait(0.2)
        self.assertIsNone(w.backfill.busy)
        w.pause()
        self.wait_backfill()
        self.assertGreater(w.cache.ready_below(w.frame_index()), 8)

    def test_seek_bar_drag_then_release_is_exact(self):
        w = self.w
        w.slider_pressed()
        w.slider.setSliderDown(True)
        for v in range(0, 280, 7):
            w.slider.setValue(v)
        app.processEvents()
        w.slider.setValue(237)
        w.slider.setSliderDown(False)
        w.slider_released()
        self.assertEqual((w.frame_index(), shown_index(w)), (237, 237))

    def test_seek_bar_click_seeks(self):
        """ドラッグせずに値が変わった (溝のクリックなど) ときも、そのコマへ移動する。"""
        self.w.slider.setValue(150)
        self.assertEqual(shown_index(self.w), 150)

    def test_keys(self):
        w = self.w
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        for _ in range(3):
            w.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Period, Qt.NoModifier, "."))
        self.assertEqual(shown_index(w), 3)
        w.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_End, Qt.NoModifier))
        self.assertEqual(shown_index(w), 299)
        w.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Home, Qt.NoModifier))
        self.assertEqual(shown_index(w), 0)

    def test_play_and_pause(self):
        w = self.w
        self.assertTrue(w.decoder.started.wait(20))
        w.play()
        wait(1.0)
        w.pause()
        self.assertGreater(w.cur_t, 0.3)
        self.assertLess(w.cur_t, 1.5)
        # 一時停止後に表示しているコマと、時刻・フレーム番号が一致している
        self.assertEqual(shown_index(w), w.frame_index())
        w.step(1)
        self.assertEqual(shown_index(w), w.frame_index())

    def test_ab_loop(self):
        w = self.w
        w.seek_paused(0.5)
        w.set_point("A")
        w.seek_paused(0.8)
        w.set_point("B")
        w.seek_paused(0.6)
        w.play()
        times = []
        for _ in range(15):
            wait(0.1)
            times.append(w.cur_t)
        w.pause()
        self.assertTrue(all(0.5 - 0.01 <= t <= 0.8 + 0.05 for t in times), times)
        self.assertLess(min(times[5:]), 0.65)        # 一度は A へ戻っている

    def test_10bit_422_video_steps(self):
        """10bit 4:2:2 の動画でも、シーク・コマ送りで狙ったコマが出る。"""
        w = self.w
        w.load(make_video(Fraction(60), 120, gop=30, pix_fmt="yuv422p10le"))
        w.seek_paused(50 / 60)
        for expected in [51, 52, 51, 50, 49, 25, 24]:
            w.step(expected - w.frame_index())
            self.assertEqual(shown_index(w), expected)

    def test_paused_position_is_prefilled(self):
        """停止中は今の位置から先読みしておき、再生ボタンではデコードをやり直さずにそれを使う。"""
        w = self.w
        self.assertTrue(w.decoder.started.wait(20))     # デコードプロセスの起動を待つ
        w.seek_paused(150 / 120)
        wait(0.5)
        self.assertEqual(w.decoder.params[0], w.cur_t)
        self.assertGreater(w.decoder.buffered(), 8)
        session = w.decoder.session
        w.play()
        wait(0.3)
        w.pause()
        self.assertEqual(w.decoder.session, session)
        self.assertGreater(w.frame_index(), 150)

    def test_whole_file_loop(self):
        w = self.w
        self.assertTrue(w.decoder.started.wait(20))
        w.toggle_loop()
        w.seek_paused(2.2)
        w.play()
        indices = []
        deadline = time.perf_counter() + 3
        while time.perf_counter() < deadline:
            wait(0.05)
            indices.append(w.frame_index())
            if any(b < a for a, b in zip(indices, indices[1:])):
                break
        w.pause()
        self.assertTrue(w.loop_on)
        self.assertTrue(any(b < a for a, b in zip(indices, indices[1:])), indices)   # 先頭へ戻った

    def test_end_without_loop_pauses(self):
        w = self.w
        self.assertTrue(w.decoder.started.wait(20))
        w.seek_paused(2.3)
        w.play()
        deadline = time.perf_counter() + 3
        while w.playing and time.perf_counter() < deadline:
            wait(0.05)
        self.assertFalse(w.playing)
        self.assertGreaterEqual(w.frame_index(), 290)

    def test_plays_at_video_fps_by_default(self):
        w = self.w
        self.assertIsNone(w.fps_combo.currentData())
        self.assertEqual(w.play_fps(), 120)
        self.assertEqual(w.speed(), 1)

    def test_sdi_sequence_uses_frames_shown_on_screen(self):
        """SDI に順番に並べるのは画面に出た新しいコマ。120fps の動画を 60Hz の画面で出すと画面には
        1 秒に 60 コマしか出ないので、59.94 の出力には 1 枚ずつ並べる (2 枚に 1 枚ではない)。"""
        w = self.w
        w.sdi = mock.Mock()
        w.sdi.mode.fps = 60000 / 1001
        w.playing = True
        try:
            w.hz = 120.0
            w.update_sdi_sequence()
            self.assertEqual(w.sdi.sequence, (1, 2))
            w.hz = 60.0
            w.update_sdi_sequence()
            self.assertEqual(w.sdi.sequence, (1, 1))
        finally:
            w.playing = False
            w.sdi = None

    def test_forced_fps_changes_speed_not_numbering(self):
        """「60 で強制」なら 120fps の動画を 1 秒に 60 コマずつ再生する。コマ番号は動画のまま。"""
        w = self.w
        self.assertTrue(w.decoder.started.wait(20))
        w.fps_combo.setCurrentIndex(w.fps_combo.findData(60))
        self.assertEqual(w.frame_count(), 300)
        self.assertAlmostEqual(w.speed(), 0.5)
        w.seek_paused(0)
        w.play()
        wait(0.3)                         # 再生が始まるまでの分を除く
        start, t = w.frame_index(), time.perf_counter()
        wait(1.0)
        advanced = (w.frame_index() - start) / (time.perf_counter() - t)
        w.pause()
        self.assertAlmostEqual(advanced, 60, delta=12)
        w.step(1)                         # コマ送りは動画の 1 コマずつ
        self.assertEqual(shown_index(w), w.frame_index())
        w.fps_combo.setCurrentIndex(0)
        self.assertEqual(w.speed(), 1)

    def test_zoom_selection_and_undo(self):
        v = self.w.view
        v.zoom_to_rect(QRectF(v.width() * 0.4, v.height() * 0.4, v.width() * 0.2, v.height() * 0.2))
        self.assertAlmostEqual(v.zoom_level(), 5.0, places=1)
        self.assertIsNotNone(v.minimap_rect())
        v.undo()
        self.assertAlmostEqual(v.zoom_level(), 1.0, places=3)

    def test_bad_file_shows_message(self):
        bad = os.path.join(os.path.dirname(self.path), "not_a_video.mp4")
        with open(bad, "wb") as f:
            f.write(b"this is not a video" * 100)
        with mock.patch.object(QMessageBox, "warning") as warn:
            self.w.load(bad)
        warn.assert_called_once()
        self.assertEqual(self.w.path, self.path)    # 前の動画はそのまま

    def test_gpu_failure_falls_back_to_cpu(self):
        """GPU 描画が使えないと分かったら CPU 描画に切り替わり、同じコマを出し直す。"""
        w = player_gui.MainWindow.__new__(player_gui.MainWindow)
        with mock.patch.object(player_gui, "gpu_wanted", return_value=True):
            w.__init__()
        try:
            self.assertIsInstance(w.view, player_gui.GpuWindow)
            w.load(self.path)
            w.seek_paused(77 / 120)
            gpu_view = w.view
            gpu_view.fail("test")
            wait(0.2)
            self.assertIsInstance(w.view, CpuView)
            self.assertEqual(shown_index(w), 77)
            gpu_view.set_sdi(None)              # 遅れて届くタイマーなどが、消えた GPU 描画の部品に触らない
            gpu_view.render_soon()
        finally:
            w.close()


class OverlayImagesTest(unittest.TestCase):
    """GPU 描画で画像に重ねるもの: 小さな画像に分け、中身が変わったものだけ描き直す。"""

    def test_only_changed_parts_are_redrawn(self):
        import numpy as np
        from PySide6.QtCore import QRectF, QSize
        from player_frames import Picture
        from player_view import GpuWindow
        v = GpuWindow()
        v.resize(1000, 600)
        size = QSize(1250, 750)                     # 125% の画面
        self.assertEqual([p[0] for p in v.overlay_images(None, size, False)], ["placeholder"])
        v.set_picture(Picture(0.0, "nv12", 320, 180, np.zeros((270, 320), np.uint8)))
        v.stats_text = "60 fps"
        v.reset()
        v.zoom_center(4.0)

        def images():
            return {name: (image.cacheKey(), image.width() * image.height())
                    for name, image, *_ in v.overlay_images(v.minimap_rect(), size, True)}
        first = images()
        self.assertEqual(set(first), {"zoom", "stats", "mini"})
        self.assertEqual(images(), first)           # 変わらなければ同じ画像のまま
        v.tx -= 40
        v.clamp()
        panned = images()
        self.assertEqual({n for n in first if first[n] != panned[n]}, {"mini"})
        self.assertLess(panned["mini"][1], 1250 * 750 / 10)
        v.sel = QRectF(-50, -50, 5000, 5000)        # 画面からはみ出した選択枠は、画面の大きさまで
        self.assertEqual(images()["sel"][1], 1250 * 750)
        v.sel = QRectF(2000, 2000, 10, 10)          # 全部が画面の外なら描かない
        self.assertNotIn("sel", images())


if __name__ == "__main__":
    unittest.main()


class CameraModeMenuTest(unittest.TestCase):
    """カメラの形式 (解像度・fps) のメニュー。作り物のカメラで、選ぶと開き直し、機器ごとに覚えるかを確かめる。"""

    MODES = [(1280, 720, 60.0), (1920, 1080, 60.0), (1920, 1080, 120.0)]

    class FakeSource:
        fmt, size, signal, error, effects = "nv12", (0, 0), False, "", []

        def __init__(self, device):
            self.device, self.name = device, device.name
            self.mode = device.mode

        def latest(self):
            return None

        def stats(self):
            return 0, 0

        def status(self):
            return ""

        def frame_rate(self):
            return Fraction(30)

        def close(self):
            pass

    def setUp(self):
        import tempfile
        from PySide6.QtCore import QSettings
        import player_capture
        import player_gui_live
        import player_live
        self.player_live = player_live
        ini = os.path.join(tempfile.mkdtemp(), "settings.ini")
        self.opened = []

        def fake_open(device):
            self.opened.append(device.mode)
            return self.FakeSource(device)
        self.patches = [
            mock.patch.object(player_gui_live.LiveMixin, "settings",
                              staticmethod(lambda: QSettings(ini, QSettings.IniFormat))),
            mock.patch.object(player_capture, "camera_modes", lambda index, name: list(self.MODES)),
            mock.patch.object(player_live.LiveDevice, "open", fake_open),
            mock.patch.object(player_capture.CameraWhiteBalance, "read", self.fake_wb_read),
            mock.patch.object(player_capture.CameraWhiteBalance, "apply", self.fake_wb_apply),
        ]
        self.wb_state = {"auto_on": 0, "t_cur": 4650}
        self.wb_applied = []
        for p in self.patches:
            p.start()
        self.w = player_gui.MainWindow()
        self.w.show()
        if not hasattr(self.w.view, "render_soon"):    # 入力の表示は GPU 描画用。CPU 描画のテストでは何もしない
            self.w.view.render_soon = lambda: None

    def fake_wb_read(self, name, lib=None):
        import player_capture
        return player_capture.CameraWhiteBalance(1, self.wb_state["auto_on"], 2800, 6500, self.wb_state["t_cur"], 4650)

    def fake_wb_apply(self, name, auto_on, temperature=0, lib=None):
        self.wb_applied.append((bool(auto_on), temperature))
        self.wb_state["auto_on"] = int(bool(auto_on))
        if not auto_on and temperature:
            self.wb_state["t_cur"] = temperature
        return True

    def tearDown(self):
        self.w.exit_live()
        self.w.close()
        for p in self.patches:
            p.stop()

    def test_choose_and_remember(self):
        w, combo = self.w, self.w.mode_combo
        device = self.player_live.LiveDevice("camera", 0, "GC553Pro/USB")
        w.open_live(device)
        self.assertFalse(combo.isHidden())
        self.assertEqual(combo.count(), 1 + len(self.MODES))
        self.assertEqual(combo.itemText(0), "自動 (1920×1080 60.00fps)")
        self.assertEqual(self.opened, [None])

        combo.setCurrentIndex(3)                       # 1920×1080 120fps を選ぶ → その形式で開き直す
        self.assertEqual(self.opened[-1], (1920, 1080, 120.0))
        self.assertEqual(w.live.mode, (1920, 1080, 120.0))
        self.assertEqual(combo.currentIndex(), 3)

        w.exit_live()
        self.assertTrue(combo.isHidden())
        again = self.player_live.LiveDevice("camera", 0, "GC553Pro/USB")   # 次に起動したときと同じ
        w.open_live(again)
        self.assertEqual(self.opened[-1], (1920, 1080, 120.0))
        self.assertEqual(combo.currentIndex(), 3)

        combo.setCurrentIndex(0)                       # 自動に戻すと、覚えていた形式も消す
        self.assertIsNone(self.opened[-1])
        w.exit_live()
        w.open_live(self.player_live.LiveDevice("camera", 0, "GC553Pro/USB"))
        self.assertIsNone(self.opened[-1])

    def test_camera_white_balance(self):
        """カメラ自身のホワイトバランス: 今の状態を出し、選ぶとカメラに入れ、開き直したときも入れ直す。"""
        w, combo = self.w, self.w.cam_wb_combo
        w.open_live(self.player_live.LiveDevice("camera", 0, "4K U3 Camera"))
        self.assertFalse(combo.isHidden())
        self.assertEqual(combo.itemText(0), "カメラWB: 自動")
        self.assertEqual(combo.currentData(), 4650)               # 自動が切れて 4650K に固定されている
        self.assertEqual(self.wb_applied, [])                    # 選んでいなければカメラの設定は変えない

        combo.setCurrentIndex(combo.findData("auto"))
        self.assertEqual(self.wb_applied, [(True, 0)])
        self.assertEqual(combo.currentData(), "auto")

        self.wb_state["auto_on"] = 0                              # つなぎ直して自動が切れた
        w.exit_live()
        w.open_live(self.player_live.LiveDevice("camera", 0, "4K U3 Camera"))
        self.assertEqual(self.wb_applied[-1], (True, 0))         # 覚えていた「自動」を入れ直す
        self.assertEqual(combo.currentData(), "auto")

        combo.setCurrentIndex(combo.findData(3000))
        self.assertEqual(self.wb_applied[-1], (False, 3000))
        self.assertEqual(combo.currentData(), 3000)
