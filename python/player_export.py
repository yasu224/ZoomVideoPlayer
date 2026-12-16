"""開いている動画の書き出し: A-B 区間 (無ければ全体) の、画面で拡大している範囲を切り出して動画に書く。

形式は ProRes 422 HQ (.mov)、H.264 (.mp4)、HEVC (.mp4)、Grass Valley HQX (.avi)。
書き出しは裏のスレッドで行う (デコード・切り出し・拡大縮小・書き出しは FFmpeg の中で GIL を手放すので、
画面は止まらない)。切り出しと拡大縮小は FFmpeg のフィルター (crop / scale) で行う。音声は書かない。

HQX は FFmpeg に書き出す方式が無いので、自前のエンコーダ (hqx_enc。BoatViewer のものを元にしたもの) で 1 コマずつ
符号にする。いったん簡単な AVI に書き、最後に FFmpeg で正しい AVI (索引付き。2GB を超えても読める OpenDML) に入れ直す。
確かめてあるのは FFmpeg で読み戻せることだけで、EDIUS など Grass Valley の製品で読めるかは確かめていない。
"""
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np

from player_core import YUV_FORMATS, VideoSource
from player_live import PRORES_ENCODERS, open_encoder

# 書き出しの種類: (保存の画面に出す名前, 拡張子, 種類)
EXPORT_FORMATS = [("ProRes 422 HQ", ".mov", "prores"), ("H.264", ".mp4", "h264"), ("HEVC", ".mp4", "hevc"),
                  ("Grass Valley HQX", ".avi", "hqx")]
# HQX の画質 (量子化の組の番号 0〜15。小さいほど細かい)。2 は 1080p 30fps の実際の映像で 150〜200 Mbps
# (輝度の PSNR 53 dB ほど。hqx_enc の説明)。編集用の素材なので細かめにする
HQX_QUALITY = 2
# 解像度の選び方: (名前, 収める箱の大きさ。None なら元の画素のまま)
EXPORT_SIZES = [("元の画素のまま", None), ("1920×1080 に収める", (1920, 1080)), ("3840×2160 に収める", (3840, 2160))]


def export_filters():
    """保存の画面の種類の一覧 (「ProRes 422 HQ (*.mov)」など)。EXPORT_FORMATS と同じ順。"""
    return [f"{name} (*{ext})" for name, ext, _ in EXPORT_FORMATS]


def export_choice(chosen_filter):
    """保存の画面で選んだ種類の (拡張子, 種類)。知らない種類なら先頭 (ProRes)。"""
    filters = export_filters()
    _, ext, kind = EXPORT_FORMATS[filters.index(chosen_filter) if chosen_filter in filters else 0]
    return ext, kind


def export_path(path, chosen_filter):
    """選んだ種類の拡張子が付いていなければ付ける (MP4 に ProRes は入れられないので、種類に合わせる)。"""
    ext, _ = export_choice(chosen_filter)
    return path if os.path.splitext(path)[1].lower() == ext else path + ext


def source_bits(pix_fmt):
    """デコード結果の形式のビット数 (知らない形式は名前から。p10 / p12 / p16 を含めばそのビット数)。"""
    if pix_fmt in YUV_FORMATS:
        return YUV_FORMATS[pix_fmt][3]
    for bits in (16, 12, 10):
        if f"p{bits}" in pix_fmt:
            return bits
    return 8


def encoder_candidates(kind, ten_bit):
    """種類ごとの FFmpeg の書き出し方式の候補 (書き出し方式, 渡す形式, 設定)。上から、使えて開けるものを使う。
    HQX は FFmpeg で書けないので、ここには無い (Exporter が hqx_enc で書く)。

    H.264 は 8bit 4:2:0 (どこでも再生できる)。HEVC は元が 10bit 以上なら 10bit (Main10) で書く。
    VideoToolbox (macOS) はハードウェアで速い。ソフト (libx264 / libx265) は画質の段階 (crf) で書く。
    """
    import av
    if kind == "prores":
        table = [(codec, pix or "p210le", options) for codec, pix, options in PRORES_ENCODERS]
    elif kind == "hevc" and ten_bit:
        table = [("hevc_videotoolbox", "p010le", {"profile": "main10"}),
                 ("libx265", "yuv420p10le", {"preset": "medium", "crf": "18"})]
    elif kind == "hevc":
        table = [("hevc_videotoolbox", "nv12", {}), ("libx265", "yuv420p", {"preset": "medium", "crf": "20"})]
    else:
        table = [("h264_videotoolbox", "nv12", {}), ("libx264", "yuv420p", {"preset": "medium", "crf": "16"})]
    return [c for c in table if c[0] in av.codecs_available]


def visible_rect(s, tx, ty, view_w, view_h, img_w, img_h):
    """画面に見えている画像の範囲 (画像の画素の x, y, 幅, 高さ)。画面座標 = 画像座標 × s + (tx, ty)。

    色差が縮んでいる形式でも切れるよう、位置と大きさは偶数にそろえる。全体表示なら画像全体。
    """
    x0 = max(0.0, -tx / s)
    y0 = max(0.0, -ty / s)
    x1 = min(float(img_w), (view_w - tx) / s)
    y1 = min(float(img_h), (view_h - ty) / s)
    x, y = int(x0) & ~1, int(y0) & ~1
    w = max(2, (int(round(x1)) - x) & ~1)
    h = max(2, (int(round(y1)) - y) & ~1)
    return x, y, min(w, (img_w - x) & ~1), min(h, (img_h - y) & ~1)


def fit_size(w, h, box):
    """切り出した w × h を、縦横比のまま box (幅, 高さ) に収めた大きさ (偶数)。box が None ならそのまま。"""
    if box is None:
        return w, h
    k = min(box[0] / w, box[1] / h)
    return max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)


class Exporter:
    """src_path の start_t〜end_t 秒のコマ (両端を含む) を、crop (x, y, 幅, 高さ) で切り出し、size (幅, 高さ) に
    拡大縮小して out_path へ書き出す。作るときに書き出し方式を開き (開けなければ例外)、start() で裏のスレッドが書く。

    done / total で進み具合、error に失敗の理由、finished で終わったかが分かる。cancel() で止めると、
    書きかけのファイルは消す。pixelated なら拡大を最近傍にする (画面の「ピクセル表示」と同じ見え方)。
    """

    def __init__(self, src_path, out_path, kind, start_t, end_t, crop, size, pixelated=False):
        self.src = VideoSource(src_path)
        try:
            self.fps = self.src.fps
            rate = self.src.stream.average_rate or Fraction(self.fps).limit_denominator(1001)
            self.rate = Fraction(rate)
            self.start_t, self.end_t = start_t, end_t
            self.crop, self.size, self.pixelated = crop, size, pixelated
            self.out_path = out_path
            self.total = max(1, round((end_t - start_t) * self.fps) + 1)
            self.done = 0
            self.error = None
            self.finished = False
            self._cancel = threading.Event()
            self.hqx = kind == "hqx"
            if self.hqx:
                self._open_hqx()
            else:
                self._open_encoder(kind)
        except Exception:
            self.src.close()
            raise
        self._thread = threading.Thread(target=self._run, name="exporter", daemon=True)

    def _open_encoder(self, kind):
        """FFmpeg の書き出し方式を、候補の上から開く (開けたものを使う)。"""
        ten_bit = source_bits(self.src.pix_fmt) > 8
        errors = []
        for codec, pix, options in encoder_candidates(kind, ten_bit):
            try:
                self.container, self.stream = open_encoder(self.out_path, codec, pix, options, *self.size, self.rate)
                self.codec, self.pix = codec, pix
                break
            except Exception as e:
                errors.append(f"{codec}: {e}")
        else:
            raise RuntimeError("書き出し方式を開けません\n" + "\n".join(errors or ["使える書き出し方式がありません"]))
        self._copy_color()

    def _open_hqx(self):
        """HQX の書き出しの準備: 渡す形式 (元が 12 bit 以上なら 12 bit、それ以外は 10 bit の 4:2:2) と、一時的な AVI。"""
        import hqx_enc
        self.hqx_bits = 12 if source_bits(self.src.pix_fmt) > 10 else 10
        self.pix = f"yuv422p{self.hqx_bits}le"
        self.codec = "HQX (C 版)" if hqx_enc._native() else "HQX (numpy 版。遅い)"
        self._part = self.out_path + ".part"
        self._raw = open(self._part, "wb")
        self._raw.write(hqx_enc.avi_header(self.size[0], self.size[1], float(self.rate)))

    def _copy_color(self):
        """元の動画の色の情報 (BT.709 / BT.601、映像範囲 / フル範囲) を書き出す動画にも書く。"""
        src, dst = self.src.stream.codec_context, self.stream.codec_context
        for name in ("color_range", "colorspace", "color_primaries", "color_trc"):
            try:
                value = getattr(src, name)
                if value:
                    setattr(dst, name, value)
            except (AttributeError, ValueError, TypeError):
                pass

    def start(self):
        self._thread.start()

    def cancel(self):
        self._cancel.set()

    @property
    def cancelled(self):
        return self._cancel.is_set()

    def wait(self, timeout=None):
        self._thread.join(timeout)

    def _graph(self, frame):
        """切り出し → 拡大縮小 → 書き出し方式の形式、のフィルター。"""
        import av.filter
        x, y, w, h = self.crop
        graph = av.filter.Graph()
        nodes = [graph.add_buffer(width=frame.width, height=frame.height, format=frame.format.name,
                                  time_base=self.src.stream.time_base)]
        if (x, y, w, h) != (0, 0, frame.width, frame.height):
            nodes.append(graph.add("crop", f"{w}:{h}:{x}:{y}"))
        if (w, h) != tuple(self.size):
            flags = "neighbor" if self.pixelated else "lanczos"
            nodes.append(graph.add("scale", f"{self.size[0]}:{self.size[1]}:flags={flags}"))
        nodes.append(graph.add("format", self.pix))
        nodes.append(graph.add("buffersink"))
        for a, b in zip(nodes, nodes[1:]):
            a.link_to(b)
        graph.configure()
        return graph

    def _frames(self):
        """書き出すコマを、切り出し・拡大縮小・形式の変換をしてから順に返す。"""
        half = 0.5 / self.fps
        graph = None
        count = 0
        self.src.seek(self.start_t)
        while not self._cancel.is_set() and count < self.total:
            frame = self.src.next()
            if frame is None:
                return
            t = self.src.frame_time(frame)
            if t < self.start_t - half:
                continue                   # キーフレームから A の手前まで
            if t > self.end_t + half:
                return
            if graph is None:
                graph = self._graph(frame)
            graph.push(frame)
            out = graph.pull()
            out.pts = count
            out.time_base = 1 / self.rate
            count += 1
            yield out

    def _run(self):
        try:
            if self.hqx:
                self._write_hqx()
            else:
                for out in self._frames():
                    for packet in self.stream.encode(out):
                        self.container.mux(packet)
                    self.done += 1
                if not self._cancel.is_set():
                    for packet in self.stream.encode():
                        self.container.mux(packet)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            if not self.hqx:
                try:
                    self.container.close()
                except Exception as e:
                    self.error = self.error or f"ファイルを閉じられません: {type(e).__name__}: {e}"
            self.src.close()
            if self._cancel.is_set():
                try:
                    os.remove(self.out_path)      # 止めたら書きかけは残さない
                except OSError:
                    pass
            self.finished = True

    def _write_hqx(self):
        """HQX: 何コマかを並べて符号にし (C 版は呼んでいる間 GIL を手放す)、順に一時的な AVI へ書く。
        最後に FFmpeg で正しい AVI に入れ直す。"""
        import hqx_enc
        workers = max(1, min(8, os.cpu_count() or 1))
        pending = deque()                      # 符号にしている途中のコマ (古い順)

        def encode(frame):
            planes = []
            for plane, cols in zip(frame.planes[:3], (frame.width, (frame.width + 1) // 2, (frame.width + 1) // 2)):
                a = np.frombuffer(plane, np.uint16).reshape(frame.height, plane.line_size // 2)
                planes.append(a[:, :cols])
            return hqx_enc.encode_yuv(*planes, self.hqx_bits, HQX_QUALITY)

        def flush(n):
            while len(pending) > n:
                self._raw.write(hqx_enc.avi_chunk(pending.popleft().result()))
                self.done += 1
        try:
            with ThreadPoolExecutor(workers, thread_name_prefix="hqx") as pool:
                for out in self._frames():
                    pending.append(pool.submit(encode, out))
                    flush(workers * 2)
                if not self._cancel.is_set():
                    flush(0)
        finally:
            self._raw.close()
        try:
            if not self._cancel.is_set():
                self._remux_hqx()
        finally:
            try:
                os.remove(self._part)
            except OSError:
                pass

    def _remux_hqx(self):
        """一時的な AVI の HQX のコマを、そのまま (符号にし直さず) FFmpeg の AVI に入れ直す。"""
        import av
        with av.open(self._part, format="avi") as src, av.open(self.out_path, "w", format="avi") as dst:
            ist = src.streams.video[0]
            ost = dst.add_stream_from_template(ist, opaque=True)
            for packet in src.demux(ist):
                if packet.dts is None:
                    continue
                packet.stream = ost
                dst.mux(packet)
