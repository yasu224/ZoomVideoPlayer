"""失敗したときの動きのテスト: プロセスが落ちる、ディスクが外れる、書けないなどを起こして、
知らせること・使い続けられること・元のファイルを失わないことを確かめる。"""
import os
import sys
import tempfile
import time
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

import player_encode
import player_errors
import player_export
import player_gui
import player_live
from player_export import Exporter
from tests.videos import make_video, read_index_picture

app = QApplication.instance() or QApplication([])


def wait_until(done, timeout=20):
    """done() が真になるまで、画面の処理を回しながら待つ。"""
    deadline = time.perf_counter() + timeout
    while not done() and time.perf_counter() < deadline:
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()
    return done()


class ExportKeepsOldFileTest(unittest.TestCase):
    """上書きする書き出しが失敗・中止になっても、元のファイルは残る。"""

    def setUp(self):
        self.src = make_video(Fraction(60), 30)
        self.dir = tempfile.mkdtemp()
        self.out = os.path.join(self.dir, "old.mp4")
        with open(self.out, "wb") as f:
            f.write(b"OLD")

    def exporter(self, kind="h264", src=None, end=29 / 60):
        return Exporter(src or self.src, self.out, kind, 0, end, (0, 0, 320, 180), (320, 180))

    def assert_old_kept(self):
        with open(self.out, "rb") as f:
            self.assertEqual(f.read(), b"OLD")
        self.assertEqual(os.listdir(self.dir), [os.path.basename(self.out)])      # 書きかけも残らない

    def test_failure(self):
        for kind, name in (("h264", "old.mp4"), ("hqx", "old.avi")):
            with self.subTest(kind=kind):
                new = os.path.join(self.dir, name)
                os.replace(self.out, new)
                self.out = new
                ex = self.exporter(kind)
                with mock.patch.object(ex, "_graph", side_effect=OSError("No space left on device")):
                    ex.start()
                    ex.wait(30)
                self.assertIn("No space left", ex.error)
                self.assert_old_kept()

    def test_cancel(self):
        ex = self.exporter()
        ex.cancel()
        ex.start()
        ex.wait(30)
        self.assert_old_kept()

    def test_encoder_cannot_open(self):
        bad = [("libx264", "nosuch", {})]
        with mock.patch.object(player_export, "encoder_candidates", return_value=bad):
            self.assertRaises(RuntimeError, self.exporter)
        self.assert_old_kept()
        # 録画は決めた名前へ直接書くが、始められなければ元のファイルは残す
        self.assertRaises(RuntimeError, player_encode.open_first, self.out, bad, 320, 180, Fraction(30))
        self.assert_old_kept()

    def test_success_replaces(self):
        ex = self.exporter()
        ex.start()
        ex.wait(30)
        self.assertEqual((ex.error, ex.warning, ex.done), (None, None, 30))
        self.assertGreater(os.path.getsize(self.out), 100)
        self.assertEqual(os.listdir(self.dir), ["old.mp4"])

    def test_cannot_replace_keeps_result(self):
        """置き換えられなければ (Windows でほかのソフトが開いているなど)、書けた動画の場所を知らせる。"""
        ex = self.exporter()
        with mock.patch.object(player_export.os, "replace", side_effect=PermissionError("in use")):
            ex.start()
            ex.wait(30)
        self.assertIn(ex.part, ex.error)
        self.assertTrue(os.path.exists(ex.part))
        with open(self.out, "rb") as f:
            self.assertEqual(f.read(), b"OLD")

    def test_truncated_source_is_reported(self):
        """元の動画が途中で切れていたら、書けた分を残して知らせる。"""
        whole = make_video(Fraction(60), 300, codec="ffv1")
        cut = os.path.join(tempfile.mkdtemp(), "cut.mkv")
        with open(whole, "rb") as f, open(cut, "wb") as g:
            data = f.read()
            g.write(data[:len(data) // 2])
        ex = self.exporter(src=cut, end=299 / 60)
        ex.start()
        ex.wait(30)
        self.assertIsNone(ex.error)
        self.assertIn("しか読めませんでした", ex.warning)
        self.assertTrue(0 < ex.done < 300)

    def test_finished_even_if_cleanup_fails(self):
        """片付けで思わぬ失敗があっても、画面側が待ち続けないよう finished を立てる。"""
        import threading
        ex = self.exporter()
        close = ex.src.close
        self.addCleanup(close)
        with mock.patch.object(ex.src, "close", side_effect=ValueError("x")), mock.patch.object(threading, "excepthook"):
            ex.start()
            ex.wait(30)
        self.assertTrue(ex.finished)

    def test_no_frames_is_an_error(self):
        ex = self.exporter()
        with mock.patch.object(ex.src, "next", return_value=None):
            ex.start()
            ex.wait(30)
        self.assertIn("コマを読めませんでした", ex.error)
        self.assert_old_kept()


class WindowFailureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = make_video(Fraction(60), 600, gop=30)

    def setUp(self):
        patcher = mock.patch.object(QMessageBox, "warning")
        self.warn = patcher.start()
        self.addCleanup(patcher.stop)
        self.w = player_gui.MainWindow()
        self.addCleanup(self.w.close)
        self.w.show()
        self.w.load(self.path)
        self.assertTrue(self.w.decoder.started.wait(20))

    def test_decoder_killed_while_playing(self):
        """再生中にデコード用プロセスが落ちたら、止めて知らせ、もう一度再生できる。"""
        w = self.w
        w.play()
        self.assertTrue(wait_until(lambda: w.frame_index() > 5))
        w.decoder.proc.kill()
        self.assertTrue(wait_until(lambda: self.warn.called))
        self.assertFalse(w.playing)
        self.assertIn("デコードが突然止まりました", self.warn.call_args[0][2])
        w.seek_paused(1.0)
        w.play()
        self.assertTrue(wait_until(lambda: w.frame_index() > 70))
        self.warn.assert_called_once()

    def test_decoder_killed_while_paused(self):
        """停止中に落ちていたら、再生するときに作り直す。止めるのを長く待たない。"""
        w = self.w
        w.decoder.proc.kill()
        w.decoder.proc.join(5)
        w.decoder.active = True
        start = time.perf_counter()
        w.decoder.stop()
        self.assertLess(time.perf_counter() - start, 1.0)
        w.play()
        self.assertTrue(wait_until(lambda: w.frame_index() > 5))
        self.warn.assert_not_called()

    def test_failed_load_keeps_current_video(self):
        """再生の準備に失敗したら知らせ、前の動画をそのまま使える。"""
        w = self.w
        with mock.patch.object(player_gui, "Decoder", side_effect=OSError("Cannot allocate memory")):
            w.load(make_video(Fraction(30), 60))
        self.assertIn("Cannot allocate memory", self.warn.call_args[0][2])
        self.assertEqual((w.path, w.frame_count()), (self.path, 600))
        w.seek_paused(1.0)
        self.assertEqual(read_index_picture(w.view.picture), 60)
        w.play()
        self.assertTrue(wait_until(lambda: w.frame_index() > 65))

    def test_gpu_failure_while_file_is_gone(self):
        """GPU 描画が使えなくなったときに動画も開き直せなければ、閉じて開く前の状態に戻す (描画のエラーを出し続けない)。"""
        with mock.patch.object(player_gui, "gpu_wanted", return_value=True):
            w = player_gui.MainWindow()
        self.addCleanup(w.close)
        w.load(self.path)
        w.seek_paused(0.5)
        with mock.patch.object(player_gui, "VideoSource", side_effect=OSError("gone")):
            w.fall_back_to_cpu("test")
        self.assertIsInstance(w.view, player_gui.CpuView)
        self.assertFalse(w.view.has_image())
        self.assertFalse(w.play_btn.isEnabled())
        w.view.grab()
        self.assertTrue(w.load(self.path))
        self.assertEqual(read_index_picture(w.view.picture), 0)

    def test_hw_toggle_keeps_position_and_range(self):
        w = self.w
        w.point_a, w.point_b = 1.0, 2.0
        w.seek_paused(1.5)
        w.hw_toggled()
        self.assertEqual((w.point_a, w.point_b, w.frame_index()), (1.0, 2.0, 90))

    def test_unreadable_while_paused(self):
        """停止中のシークやコマ送りで読めなければ知らせ、今のコマを残す。読めるようになれば続けられる。"""
        w = self.w
        w.seek_paused(0.5)
        with mock.patch.object(w.src.__class__, "seek", side_effect=OSError(5, "Input/output error")):
            for action in (lambda: w.seek_paused(5.0), lambda: w.step(1)):
                self.warn.reset_mock()
                with mock.patch.object(w.src, "next", side_effect=OSError(5, "Input/output error")):
                    action()
                self.warn.assert_called_once()
                self.assertEqual(w.frame_index(), 30)
        w.step(1)
        self.assertEqual(read_index_picture(w.view.picture), 31)

    def test_recording_failure_is_reported_at_once(self):
        """録画が途中で失敗したら、止めるのを待たずに知らせる。"""
        recorder = mock.Mock(error="OSError: No space left on device", unfinished=False, written=3, dropped=0,
                             path="rec.mov", codec="x")
        recorder.elapsed.return_value = 1.0
        w = self.w
        w.live = mock.Mock(effects=[], error="", signal=True, fps=30.0)
        w.live.stats.return_value = (0, 0)
        w.live.status.return_value = ""
        w.live_received = 0
        w.recorder = recorder
        try:
            w.live_stats(30.0)
            self.assertTrue(wait_until(lambda: self.warn.called, 5))
        finally:
            w.live = None
        self.assertIsNone(w.recorder)
        recorder.stop.assert_called_once()
        self.assertIn("No space left", self.warn.call_args[0][2])


class CameraProcessTest(unittest.TestCase):
    def setUp(self):
        path = make_video(Fraction(60), 600, gop=30)
        self.cam = player_live.CameraInput(SimpleNamespace(index=path, name="file", mode=None)).open()
        self.addCleanup(self.cam.close)

    def frames(self, n):
        got = []

        def more():
            picture = self.cam.latest()
            if picture is not None:
                got.append(picture)
            return len(got) >= n
        return wait_until(more)

    def test_reopens_when_process_dies(self):
        """カメラの読み取りのプロセスが落ちたら、開き直して映像を続ける。受け取った数は戻らない。"""
        self.assertTrue(self.frames(3))
        self.cam.error = "古いエラー"
        before, names = self.cam.stats()[0], list(self.cam._shm_names)
        self.cam._proc.kill()
        self.cam._proc.join(5)
        self.assertIn("開き直しています", self.cam.status())
        self.assertTrue(self.frames(3))
        self.assertGreater(self.cam.stats()[0], before)
        self.assertNotIn("開き直しています", self.cam.status())
        self.assertEqual(self.cam.error, "")
        for name in names:                       # 落ちたプロセスの共有メモリは残さない
            with self.assertRaises(FileNotFoundError):
                player_live.attach_shared_memory(name)

    def test_gives_up_after_repeated_deaths(self):
        with mock.patch.object(self.cam, "open") as reopen:
            self.cam._proc.kill()
            self.cam._proc.join(5)
            for _ in range(self.cam.MAX_RESTARTS + 2):
                status = self.cam.status()
        self.assertEqual(reopen.call_count, self.cam.MAX_RESTARTS)
        self.assertIn("続けて止まりました", status)

    def test_lock_left_by_dead_process(self):
        """プロセスが共有の数値をロックしたまま落ちても、画面側は固まらない。"""
        import threading
        self.assertTrue(self.frames(1))
        held, release = threading.Event(), threading.Event()

        def hold():
            with self.cam._state.get_lock():
                held.set()
                release.wait(10)
        thread = threading.Thread(target=hold)
        thread.start()
        held.wait(5)
        try:
            start = time.perf_counter()
            self.assertIsNone(self.cam.latest())
            self.cam.stats()
            self.cam.signal
            self.assertLess(time.perf_counter() - start, 1.0)
        finally:
            release.set()
            thread.join()


class ErrorReporterTest(unittest.TestCase):
    def test_logs_and_shows_once(self):
        """受け取られなかった例外を記録して 1 度だけ知らせる。別のスレッドのものも、画面には GUI のスレッドで出す。"""
        import threading
        path = os.path.join(tempfile.mkdtemp(), "sub", "error.log")
        reporter = player_errors.ErrorReporter(path)

        def fail():
            raise ValueError("こわれた")
        old = sys.excepthook, threading.excepthook
        shown_in = []
        with mock.patch.object(QMessageBox, "warning",
                               side_effect=lambda *a: shown_in.append((threading.current_thread(), a[2]))), \
                mock.patch("traceback.print_exception"):
            reporter.install()
            try:
                QTimer.singleShot(0, fail)
                QTimer.singleShot(0, fail)
                self.assertTrue(wait_until(lambda: shown_in, 5))
                thread = threading.Thread(target=lambda: {}["key"])
                thread.start()
                thread.join()
                self.assertTrue(wait_until(lambda: len(shown_in) == 2, 5))
            finally:
                sys.excepthook, threading.excepthook = old
        self.assertEqual({t for t, _ in shown_in}, {threading.main_thread()})
        self.assertIn("こわれた", shown_in[0][1])
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(text.count("ValueError: こわれた"), 1)
        self.assertIn("KeyError", text)

    def test_unwritable_log_still_shows(self):
        blocker = os.path.join(tempfile.mkdtemp(), "file")
        open(blocker, "w").close()
        reporter = player_errors.ErrorReporter(os.path.join(blocker, "error.log"))
        self.assertFalse(reporter._log("x"))


if __name__ == "__main__":
    unittest.main()
