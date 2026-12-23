"""想定外のエラー (どこでも受け取られなかった例外) を、記録に残して画面で知らせる。

配布した .app / .exe には標準エラー出力を見る所が無く、何もしないと失敗に気づけない。
"""
import os
import sys
import threading
import time
import traceback

from PySide6.QtCore import QObject, QStandardPaths, Qt, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

MAX_LOG_BYTES = 1024 * 1024      # 記録がこれより大きくなったら、古いほうを .old にして書き直す


def log_path():
    """記録のファイル (アプリごとのデータのフォルダーの error.log)。"""
    return os.path.join(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation), "error.log")


class ErrorReporter(QObject):
    """install() で、受け取られなかった例外を引き受ける。同じ所の同じ種類のエラーは 1 度だけ扱う
    (書き換えのたびに起きるエラーで、画面や記録があふれないように)。"""

    raised = Signal(str)          # 別のスレッドで起きても、画面には GUI のスレッドで出す

    def __init__(self, path=None):
        super().__init__()
        self.path = path or log_path()
        self.seen = set()
        self.showing = False
        self.raised.connect(self._show, Qt.QueuedConnection)

    def install(self):
        sys.excepthook = self.handle
        threading.excepthook = lambda args: self.handle(args.exc_type, args.exc_value, args.exc_traceback)

    def handle(self, kind, value, tb):
        if issubclass(kind, KeyboardInterrupt):
            return sys.__excepthook__(kind, value, tb)
        if sys.stderr is not None:                    # Windows の .exe には無い
            traceback.print_exception(kind, value, tb)
        last = traceback.extract_tb(tb)[-1:]
        key = (kind, *((f.filename, f.lineno) for f in last))
        if key in self.seen:
            return
        self.seen.add(key)
        logged = self._log("".join(traceback.format_exception(kind, value, tb)))
        self.raised.emit(f"{kind.__name__}: {value}" + (f"\n\n詳しい記録: {self.path}" if logged else ""))

    def _log(self, text):
        """記録に書き足す。書けたか (空き容量が無いなどで書けなくても、画面では知らせる)。"""
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            if os.path.exists(self.path) and os.path.getsize(self.path) > MAX_LOG_BYTES:
                os.replace(self.path, self.path + ".old")
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}\n")
            return True
        except OSError:
            return False

    def _show(self, text):
        if self.showing:                 # 出している間に起きた別のエラーは、記録だけにする
            return
        self.showing = True
        try:
            QMessageBox.warning(QApplication.activeWindow(), "エラー", f"想定外のエラーが起きました。\n{text}")
        finally:
            self.showing = False
