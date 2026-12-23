"""映像入力 (カメラ、Blackmagic の SDI 入力) と、その録画。

入力は画面側へ「最新のコマ」を渡すだけの作り。コマは入力ごとに何枚かのバッファを順に使い、
画面が表示中の 1 枚 (held) と最新の 1 枚 (latest) には書かない。画面側は書き換えのたびに latest() を呼び、
新しいコマがあれば表示する (古いコマは自然に手放される)。
- SDI 入力: DeckLink のライブラリ (sdi/) が受け取り、P210 (10bit 4:2:2) にほどいてバッファへ書く
- カメラ: FFmpeg (macOS は AVFoundation、Windows は DirectShow) から NV12 で受け取る (別プロセス: player_capture)
どちらも画面 (GPU) がそのまま読める形式で、録画 (HEVC) にもそのまま渡せる。
"""
import ctypes
import queue
import threading
import time
from fractions import Fraction

import numpy as np

import player_capture as capture
import player_sdi
from player_capture import camera_names
from player_core import attach_shared_memory, fill_frame, frame_size, unlink_shared_memory
from player_encode import HqxWriter, encoder_candidates, open_first, output_path
from player_frames import Picture
from player_os import IS_MAC

LOCK_SECONDS = 0.05          # カメラのプロセスと共有する数値のロックを待つ長さ (ふつうは数マイクロ秒で取れる)
BUFFERS = capture.BUFFERS    # 入力ごとのバッファの数 (表示中・最新・書き込み中 + 予備)


class LiveDevice:
    """選べる入力 1 つ。kind は "sdi" か "camera"。"""

    def __init__(self, kind, index, name):
        self.kind, self.index, self.name = kind, index, name
        self.modes = None        # カメラの使える形式の一覧 (初めて開くときに読む)
        self.mode = None         # 使う人が選んだ形式 (None なら自動で選ぶ)

    def load_modes(self):
        """カメラの使える形式の一覧を読む (一度読んだら覚えておく)。"""
        if self.modes is None:
            self.modes = capture.camera_modes(self.index, self.name) if self.kind == "camera" else []
        return self.modes

    def label(self):
        return f"{'SDI 入力' if self.kind == 'sdi' else 'カメラ'}: {self.name}"

    def same(self, other):
        return other is not None and (self.kind, self.index, self.name) == (other.kind, other.index, other.name)

    def open(self):
        return (SdiInput if self.kind == "sdi" else CameraInput)(self).open()


def list_inputs():
    """つながっている入力。SDI 入力 (DeckLink) とカメラ。(入力のリスト, 問題があればその説明)。"""
    devices, notes = [], []
    sdi_names = set()
    lib = _sdi_lib()
    if lib is not None:
        count = lib.zvp_in_refresh()
        for dev in range(max(count, 0)):
            name = ctypes.create_string_buffer(256)
            lib.zvp_in_device_name(dev, name, 256)
            text = name.value.decode("utf-8", "replace")
            sdi_names.add(text)
            devices.append(LiveDevice("sdi", dev, text))
    for index, name in camera_names():
        # Blackmagic の機器はカメラとしても見えるが、SDI 入力として扱う (10bit のまま受け取れる)
        if any(n in name for n in sdi_names) or name.startswith("Capture screen"):
            continue
        devices.append(LiveDevice("camera", index, name))
    if not devices:
        notes.append("入力が見つかりません")
    return devices, "".join(notes)


# ---------- SDI 入力 (DeckLink) ----------
_lib_ready = False


def _sdi_lib():
    global _lib_ready
    lib = player_sdi.load_library()
    if lib is None or _lib_ready:
        return lib
    lib.zvp_in_refresh.restype = ctypes.c_int
    lib.zvp_in_device_name.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.zvp_in_open.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.zvp_in_open.restype = ctypes.c_void_p
    i32p, i64p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
    lib.zvp_in_format.argtypes = [ctypes.c_void_p, i32p, i32p, i64p, i64p, ctypes.c_char_p, ctypes.c_int,
                                  i64p, i32p, ctypes.c_char_p, ctypes.c_int]
    lib.zvp_in_set_buffers.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                       ctypes.c_int32, ctypes.c_int32]
    lib.zvp_in_latest.argtypes = [ctypes.c_void_p, ctypes.c_int64, i64p, ctypes.POINTER(ctypes.c_double)]
    lib.zvp_in_release.argtypes = [ctypes.c_void_p]
    lib.zvp_in_stats.argtypes = [ctypes.c_void_p, i64p, i64p]
    lib.zvp_in_close.argtypes = [ctypes.c_void_p]
    _lib_ready = True
    return lib


class SdiInput:
    """Blackmagic の SDI 入力。入力の形式は機器が見分け、変わったらバッファを用意し直す。"""

    fmt = "p210le"

    def __init__(self, device):
        self.device = device
        self.name = device.name
        self.handle = None
        self.bufs = []
        self.size = (0, 0)
        self.fps = 0.0
        self.mode_name = ""
        self.signal = False
        self.error = ""
        self.serial = None
        self.last_no = 0
        # ライブラリとの受け渡しに使う入れ物。書き換えのたびに (1 秒 60〜120 回) 読むので作り置く
        self._w, self._h, self._serial, self._signal = (ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int64(),
                                                        ctypes.c_int32())
        self._dur, self._scale, self._no, self._t = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64(), ctypes.c_double()
        self._name, self._err = ctypes.create_string_buffer(64), ctypes.create_string_buffer(128)
        self._format_refs = tuple(map(ctypes.byref, (self._w, self._h, self._dur, self._scale)))
        self._format_refs2 = tuple(map(ctypes.byref, (self._serial, self._signal)))
        self._latest_refs = (ctypes.byref(self._no), ctypes.byref(self._t))

    def open(self):
        lib = _sdi_lib()
        err = ctypes.create_string_buffer(256)
        handle = lib.zvp_in_open(self.device.index, err, 256)
        if not handle:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "入力を始められませんでした")
        self.handle = handle
        self._check_format()
        return self

    def _check_format(self):
        """入力の形式を読み、変わっていればバッファを用意し直す。"""
        lib = _sdi_lib()
        w, h, dur, scale, serial, signal = self._w, self._h, self._dur, self._scale, self._serial, self._signal
        name, err = self._name, self._err
        lib.zvp_in_format(self.handle, *self._format_refs, name, 64, *self._format_refs2, err, 128)
        self.signal = bool(signal.value)
        self.error = err.value.decode("utf-8", "replace") if err.value else ""
        if serial.value == self.serial and (w.value, h.value) == self.size:
            return
        self.serial = serial.value
        self.mode_name = name.value.decode("utf-8", "replace")
        self.fps = scale.value / dur.value if dur.value else 0.0
        self.size = (w.value, h.value)
        if w.value <= 0 or h.value <= 0:
            return
        bufs = [np.zeros(frame_size(self.fmt, w.value, h.value), np.uint8) for _ in range(BUFFERS)]
        ptrs = (ctypes.c_void_p * BUFFERS)(*[b.ctypes.data for b in bufs])
        lib.zvp_in_set_buffers(self.handle, ptrs, BUFFERS, w.value, h.value)
        self.bufs = bufs              # 前のバッファは、ライブラリが使わなくなってから手放す

    def latest(self):
        """前に返したものより新しいコマがあれば Picture、無ければ None。"""
        self._check_format()
        no, t = self._no, self._t
        idx = _sdi_lib().zvp_in_latest(self.handle, self.last_no, *self._latest_refs)
        if idx < 0 or idx >= len(self.bufs):
            return None
        self.last_no = no.value
        w, h = self.size
        return Picture(t.value, self.fmt, w, h, self.bufs[idx])

    def stats(self):
        frames, dropped = ctypes.c_int64(), ctypes.c_int64()
        _sdi_lib().zvp_in_stats(self.handle, ctypes.byref(frames), ctypes.byref(dropped))
        return frames.value, dropped.value

    def status(self):
        """統計の表示に出す、入力の様子。"""
        if self.error:
            return self.error
        if not self.signal:
            return "信号なし"
        return self.mode_name

    def frame_rate(self):
        """録画に使う fps (分数)。"""
        return Fraction(self.fps).limit_denominator(1001) if self.fps else Fraction(60)

    def close(self):
        if self.handle:
            _sdi_lib().zvp_in_close(self.handle)
            self.handle = None


# ---------- カメラ (FFmpeg、別プロセスで読む: player_capture) ----------
class CameraInput:
    """カメラ。別プロセス (player_capture.camera_worker) が読んで共有メモリのバッファへ書いたコマを受け取る。

    macOS では映像が届いていないとカメラの読み取りが止められないので、閉じるときに止まらなければ
    プロセスごと終わらせる。プロセスが落ちたら開き直す (_check_process。status() を呼ぶたびに確かめる)。
    """

    MAX_RESTARTS = 3                  # 続けてこの回数まで開き直す
    STABLE_SECONDS = 10.0             # 開き直してからこれだけ映れば、続けて落ちたとはみなさない

    def __init__(self, device):
        self.device = device
        self.name = device.name
        self.fmt = "nv12"
        self.size = (0, 0)
        self.fps = 0.0
        self.mode_name = ""
        self.error = ""
        self.problem = ""             # 信号なしのときに FFmpeg が返した失敗 (確かめるとき用)
        self.effects = []             # 入っている macOS のビデオエフェクト (映像が加工され、CPU も使う)
        self.last_no = 0
        self._serial = 0
        self._shm_names = []          # 知らされた共有メモリの名前 (プロセスごと終わらせたときに片付ける)
        self._shm = None
        self._views = []
        self._proc = None
        self._note = ""               # プロセスが落ちて開き直しているときの説明
        self._restarts = 0            # 続けて開き直した回数
        self._restarted_at = 0.0
        self._counts = (0, 0)         # 開き直す前までに受け取った・落としたコマ数

    def open(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self._state = ctx.Array("d", capture.initial_state())
        self._messages = ctx.Queue()
        self._stop = ctx.Event()
        self._proc = ctx.Process(target=capture.camera_worker, daemon=True,
                                 args=(self.device.index, self.name, self._state, self._messages, self._stop,
                                       self.device.mode))
        self._proc.start()
        return self

    def _poll(self):
        """子プロセスからの知らせ (形式が変わった、エラー) を受け取る。"""
        latest_format = None
        while True:
            try:
                msg = self._messages.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "format":
                latest_format = msg
                self._shm_names.append(msg[2])
            elif msg[0] == "error":
                self.error = msg[1]
            elif msg[0] == "problem":
                self.problem = msg[1]
            elif msg[0] == "effects":
                self.effects = msg[1]
            elif msg[0] == "fps":                # 最初のコマの時刻から fps が分かった
                self.fps = msg[1]
                self._name_mode()
        if latest_format is None:
            return
        _, serial, shm_name, fmt, w, h, fps = latest_format
        try:
            shm = attach_shared_memory(shm_name)
        except FileNotFoundError:        # すでに次の形式に変わって片付けられた
            return
        nbytes = int(np.prod(frame_size(fmt, w, h)))
        self._views = [np.ndarray((nbytes,), np.uint8, buffer=shm.buf, offset=i * nbytes)
                       for i in range(capture.BUFFERS)]
        self._close_shm()
        self._shm = shm
        self._serial = serial
        self.fmt, self.size = fmt, (w, h)
        self.fps = fps or self._value(capture.S_FPS)     # fps をコマの時刻から求めた後の形式の知らせもある
        self._name_mode()

    def _name_mode(self):
        w, h = self.size
        self.mode_name = f"{w}×{h} {self.fps:.2f}fps" if self.fps else f"{w}×{h}"

    def _close_shm(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except BufferError:          # まだ表示中のコマが指している。捨てられたときに閉じられる
                pass
            self._shm = None

    def _check_process(self):
        """読み取りのプロセスが落ちていたら (カメラのドライバーの異常など) 開き直す。続けて落ちるならやめて知らせる。"""
        if self._proc is None:
            return
        if self._proc.is_alive():
            if self.signal:
                self._note = ""
                if time.monotonic() - self._restarted_at > self.STABLE_SECONDS:
                    self._restarts = 0
            return
        if self._restarts >= self.MAX_RESTARTS:
            self._note = "カメラの読み取りが続けて止まりました (カメラをつなぎ直し、入力を選び直してください)"
            return
        code = self._proc.exitcode
        self._unlink_left()
        self._counts = self.stats()
        self._close_shm()
        self._views, self._shm_names = [], []
        self._serial = self.last_no = 0
        self.error = self.problem = ""       # 落ちたプロセスが知らせたものは残さない
        self._restarts += 1
        self._restarted_at = time.monotonic()
        self._note = f"カメラの読み取りが止まったため、開き直しています (終了コード {code})"
        self.open()

    def _value(self, i):
        """共有の数値を 1 つ、ロックせずに読む (プロセスがロックしたまま落ちても、画面側が止まらないように)。"""
        return self._state.get_obj()[i]

    def latest(self):
        self._poll()
        lock = self._state.get_lock()
        if not lock.acquire(timeout=LOCK_SECONDS):      # プロセスがロックしたまま落ちた (_check_process で開き直す)
            return None
        try:
            st = self._state.get_obj()
            if int(st[capture.S_SERIAL]) != self._serial or not self._views:
                return None
            idx, no = int(st[capture.S_LATEST]), int(st[capture.S_LATEST_NO])
            if idx < 0 or no <= self.last_no:
                return None
            st[capture.S_HELD] = idx
            t = st[capture.S_LATEST_T]
        finally:
            lock.release()
        self.last_no = no
        w, h = self.size
        return Picture(t + no * 1e-9, self.fmt, w, h, self._views[idx])

    def stats(self):
        frames, dropped = self._counts
        return frames + int(self._value(capture.S_FRAMES)), dropped + int(self._value(capture.S_DROPPED))

    @property
    def signal(self):
        last = self._value(capture.S_LAST_AT)
        return last > 0 and time.monotonic() - last < 1.0

    def status(self):
        self._poll()
        self._check_process()
        if self._note or self.error:
            return self._note or self.error
        if not self.signal:
            return "信号なし (映像が届いていません)"
        return self.mode_name

    def frame_rate(self):
        return Fraction(self.fps).limit_denominator(1001) if self.fps else Fraction(30)

    def close(self):
        """読むのをやめる。止まらなければ (映像が届かずに待ち続けているなど) プロセスごと終わらせる。"""
        if self._proc is None:
            return
        self._stop.set()
        self._proc.join(timeout=0.5)        # 映像が届いていれば、1 コマのうちに止まる
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2)
            self._unlink_left()
        self._proc = None
        self._views = []
        self._close_shm()

    def _unlink_left(self):
        """プロセスごと終わらせたときは、子プロセスが片付けられなかった共有メモリを消す。"""
        self._poll()
        for name in self._shm_names:
            try:
                shm = attach_shared_memory(name)
            except FileNotFoundError:
                continue
            unlink_shared_memory(shm)
            try:
                shm.close()
            except BufferError:
                pass


# ---------- 録画 ----------
# 録画の種類: (保存の画面に出す名前, 使える拡張子 (先頭がその種類の標準), 形式の種類 (player_encode))。
# 拡張子で入れ物が決まる (FFmpeg が拡張子から選ぶ)。HEVC / H.264 は MP4 / QuickTime / Matroska のどれにも入る
# (Matroska は録画中にアプリが落ちても、それまでの分が読める)。ProRes は QuickTime か Matroska、HQX は AVI。
# 先頭は HEVC (入力に合わせ、SDI の 10bit 4:2:2 は 4:2:2 のまま)。標準の入れ物は Windows は MP4、macOS は QuickTime
_MOVIE_EXTS = (".mov", ".mp4", ".mkv") if IS_MAC else (".mp4", ".mov", ".mkv")
RECORD_FORMATS = [("HEVC", _MOVIE_EXTS, "hevc"), ("H.264", _MOVIE_EXTS, "h264"),
                  ("ProRes 422 HQ", (".mov", ".mkv"), "prores"), ("Grass Valley HQX", (".avi",), "hqx")]


def record_filters():
    """保存の画面の種類の一覧 (「HEVC (*.mov *.mp4 *.mkv)」など)。RECORD_FORMATS と同じ順。"""
    return [f"{name} ({' '.join('*' + e for e in exts)})" for name, exts, _ in RECORD_FORMATS]


def _record_format(chosen_filter):
    """保存の画面で選んだ種類の (使える拡張子, 形式の種類)。知らない種類 (前の版で選んだものなど) なら先頭。"""
    filters = record_filters()
    return RECORD_FORMATS[filters.index(chosen_filter) if chosen_filter in filters else 0][1:]


def record_choice(chosen_filter):
    """保存の画面で選んだ種類の (標準の拡張子, 形式の種類)。"""
    exts, kind = _record_format(chosen_filter)
    return exts[0], kind


def record_path(path, chosen_filter):
    """保存の画面で選んだ名前に、その種類で使える拡張子が付いていなければ、標準の拡張子を付ける
    (MP4 には ProRes を、AVI 以外には HQX を入れられない)。"""
    return output_path(path, _record_format(chosen_filter)[0])


def pick_encoder(fmt, kind="hevc"):
    """録画に使える最初の書き出し方式の候補 (書き出し方式, 渡す形式, 設定)。無ければ None。HQX は常に書ける。"""
    if kind == "hqx":
        return ("hqx", "yuv422p10le", {})
    candidates = encoder_candidates(kind, fmt, realtime=True)
    return candidates[0] if candidates else None


class Recorder:
    """入力のコマを動画に書き出す (形式は kind: "hevc" / "h264" / "prores" / "hqx"。入れ物は path の拡張子)。
    書き出しは裏のスレッドで行い、追いつかないコマは捨てて数える。

    HEVC: 10bit 4:2:2 の SDI 入力は HEVC の 10bit 4:2:2、カメラは 8bit 4:2:0 (Apple シリコンではハードウェア)。
    H.264: 8bit 4:2:0。ProRes: Apple ProRes 422 HQ (10bit 4:2:2)。HQX: Grass Valley HQX (10bit 4:2:2。HqxWriter)。
    書き出し方式は候補を上から開いてみて、開けたものを使う (ProRes のハードウェアが無い Mac など)。
    音声は録らない。
    """

    QUEUE_SECONDS = 2.0               # 書き出しが一時的に遅れても捨てずに待つ長さ
    QUEUE_BYTES = 1024 * 1024 * 1024  # ただし待つコマの写しはこの量まで (4K の 10bit 4:2:2 は 1 コマ 33MB
                                      # あり、2 秒分だと 4GB になる。遅いソフトの書き出しではずっと満杯になる)

    def __init__(self, path, fmt, width, height, rate, kind="hevc"):
        self.path, self.fmt, self.width, self.height, self.rate = path, fmt, width, height, rate
        self.hqx = None
        if kind == "hqx":
            self.hqx = HqxWriter(path, width, height, rate, from_bt709=True)   # 入力は画面でも BT.709 とみなす
            self.codec, self.pix = self.hqx.codec, self.hqx.pix
        else:
            candidates = encoder_candidates(kind, fmt, realtime=True)
            self.container, self.stream, self.codec, self.pix = open_first(path, candidates, width, height, rate)
        self.written = 0
        self.dropped = 0
        self.error = None
        self.unfinished = False       # 止めるときに、時間内に書き終わらなかった (ファイルが壊れているかもしれない)
        self.started_at = time.perf_counter()
        frames = min(float(rate) * self.QUEUE_SECONDS, self.QUEUE_BYTES / frame_size(fmt, width, height)[0])
        self._queue = queue.Queue(maxsize=max(4, int(frames)))
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def push(self, picture):
        """表示した入力のコマを渡す (書き出し方式に渡すフレームへ直接写して、すぐ戻る)。"""
        import av
        if (picture.fmt, picture.w, picture.h) != (self.fmt, self.width, self.height) or self.error:
            self.dropped += 1
            return
        if self._queue.full():           # 写す前に確かめる (4K では 1 回の写しが 33MB あるので無駄にしない)
            self.dropped += 1
            return
        frame = av.VideoFrame(self.width, self.height, self.fmt)
        fill_frame(frame, picture.data, self.fmt, self.width, self.height)
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        ok = False
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                if self.hqx:
                    self.hqx.write(frame)        # 形式の変換も HqxWriter が並べて行う
                    self.written = self.hqx.written
                    continue
                if self.pix != self.fmt:
                    frame = frame.reformat(format=self.pix)
                frame.pts = self.written
                for packet in self.stream.encode(frame):
                    self.container.mux(packet)
                self.written += 1
            if not self.hqx:
                for packet in self.stream.encode():
                    self.container.mux(packet)
            ok = True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self._drain()                    # 止めるときの put(None) が、満杯の待ち行列で止まらないように
        finally:
            try:
                if self.hqx:
                    # 残りを書いて仕上げる。途中で失敗したときも、それまでに書けた分は残す
                    self.hqx.close(keep_pending=ok)
                    self.written = self.hqx.written
                else:
                    self.container.close()   # 最後の書き込み (MOV / MP4 の目次) に失敗したら、壊れたファイル
            except Exception as e:
                self.error = self.error or f"ファイルを閉じられません: {type(e).__name__}: {e}"

    def _drain(self):
        """待ち行列に残っているコマを捨てる (書き出しに失敗したとき)。"""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def elapsed(self):
        return time.perf_counter() - self.started_at

    def stop(self, timeout=30):
        """残りを書き出して閉じる。timeout 秒で終わらなければ unfinished を立てる。"""
        if self._thread.is_alive():
            try:
                self._queue.put(None, timeout=timeout)
            except queue.Full:                # 書き出しのスレッドが止まっている
                pass
        self._thread.join(timeout=timeout)
        self.unfinished = self._thread.is_alive()
