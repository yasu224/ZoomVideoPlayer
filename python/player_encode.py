"""動画を書く部分: 書き出し方式の選び方と開き方、HQX の書き込み。入力の録画 (player_live.Recorder) と、
開いた動画の書き出し (player_export.Exporter) で使う。

形式の種類 (kind) は 4 つ:
  "hevc" / "h264": FFmpeg の書き出し方式 (macOS は VideoToolbox のハードウェア、無ければソフトの libx265 / libx264)
  "prores": Apple ProRes 422 HQ (10bit 4:2:2。VideoToolbox、無ければ prores_ks)
  "hqx": Grass Valley HQX (FFmpeg で書けないので hqx_enc で符号にし、AVI に入れる。HqxWriter)
"""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ProRes 422 HQ は入力によらず 10bit 4:2:2 で書く (カメラの 8bit 4:2:0 も 4:2:2 に広げる)。
# macOS は VideoToolbox (ProRes のハードウェアがある Apple シリコン (M1 Pro / Max 以降) ではハードウェア、
# 無い Mac (M1 など) では allow_sw で Apple のソフトの書き出し)。入力の形式のまま渡し、4:2:2 に広げるのも
# VideoToolbox に任せる (M1 のソフトで 1080p 250〜350 コマ/秒、4K 80〜115 コマ/秒。CPU で p210le に
# 変換してから渡すより 4 割ほど速く、変換の 1 コマ 2〜5 ms も要らない)。
# 開けない Mac と Windows は FFmpeg の prores_ks (ソフト。M1 で 1080p 34 コマ/秒、4K 11 コマ/秒なので、
# 速い PC でないと 60fps の入力ではコマを捨てる)
PRORES_VT_FORMATS = ("p210le", "nv12")       # VideoToolbox の ProRes にそのまま渡せる形式 (入力の形式)


def encoder_candidates(kind, fmt=None, realtime=False, ten_bit=False):
    """書き出し方式の候補 (書き出し方式, 渡す形式, 設定)。上から、使えて開けるものを使う。HQX は含まない (HqxWriter)。

    fmt: 入力の形式 (録画。SDI の p210le / カメラの nv12 など)。None なら書き出し (フィルターで渡す形式にする)。
    realtime: 録画 (追いつくことを優先し、ソフトは ultrafast と決まった量で書く)。そうでなければ画質の段階 (crf) で書く。
    ten_bit: 元が 10bit 以上 (書き出しの HEVC を 10bit で書く)。録画は入力の形式で決まる。
    H.264 はどこでも再生できるよう 8bit 4:2:0。HEVC は SDI の 10bit 4:2:2 の録画は 4:2:2 のまま、書き出しは
    元が 10bit 以上なら 10bit 4:2:0 (Main10)、それ以外は 8bit 4:2:0。
    """
    import av
    soft = {"preset": "ultrafast"} if realtime else {"preset": "medium"}
    if kind == "prores":
        vt_pix = fmt if fmt in PRORES_VT_FORMATS else "p210le"
        table = [("prores_videotoolbox", vt_pix, {"profile": "hq", "allow_sw": "1"}),
                 ("prores_ks", "yuv422p10le", {"profile": "hq", "vendor": "apl0"})]
    elif kind == "hevc":
        if fmt == "p210le":
            table = [("hevc_videotoolbox", "p210le", {"profile": "main42210"}), ("libx265", "yuv422p10le", soft)]
        elif ten_bit and fmt is None:
            table = [("hevc_videotoolbox", "p010le", {"profile": "main10"}),
                     ("libx265", "yuv420p10le", {**soft, "crf": "18"})]
        else:
            table = [("hevc_videotoolbox", "nv12", {}),
                     ("libx265", "yuv420p", soft if realtime else {**soft, "crf": "20"})]
    else:   # "h264"
        x264 = "nv12" if fmt == "nv12" else "yuv420p"
        table = [("h264_videotoolbox", "nv12", {}), ("libx264", x264, soft if realtime else {**soft, "crf": "16"})]
    return [c for c in table if c[0] in av.codecs_available]


def open_encoder(path, codec, pix, options, width, height, rate):
    """path に codec で書き出す (入れ物, ストリーム) を開く。開けなければ例外 (作りかけのファイルは消す)。

    options に "crf" があるソフトの書き出しと ProRes (画質の段階で量が決まる) 以外は、画素数と fps に比べた量
    (1080p 60fps で 60 Mbps ほど) にする。
    """
    import av
    container = av.open(path, "w")
    try:
        stream = container.add_stream(codec, rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, pix
        stream.time_base = 1 / rate
        if not codec.startswith("prores") and "crf" not in options:
            stream.bit_rate = int(60_000_000 * width * height * float(rate) / (1920 * 1080 * 60))
        if codec.startswith(("hevc", "libx265")) and os.path.splitext(path)[1].lower() in (".mp4", ".mov"):
            stream.codec_tag = "hvc1"            # Apple の再生ソフト (QuickTime など) は hev1 の HEVC を開けない
        if codec == "prores_ks":
            stream.thread_type, stream.thread_count = "SLICE", 0     # コアの数だけ並べて書く
        stream.options = dict(options)
        stream.codec_context.open()              # ここで開けるか確かめる (VideoToolbox の ProRes など)
    except Exception:
        container.close()
        try:
            os.remove(path)
        except OSError:
            pass
        raise
    return container, stream


def open_first(path, candidates, width, height, rate):
    """候補を上から開き、開けた (入れ物, ストリーム, 書き出し方式, 渡す形式) を返す。どれも開けなければ例外。"""
    errors = []
    for codec, pix, options in candidates:
        try:
            container, stream = open_encoder(path, codec, pix, options, width, height, rate)
            return container, stream, codec, pix
        except Exception as e:
            errors.append(f"{codec}: {e}")
    raise RuntimeError("書き出し方式を開けません\n" + "\n".join(errors or ["使える書き出し方式がありません"]))


class HqxWriter:
    """Grass Valley HQX の AVI を書く。write(frame) で 1 コマずつ渡し、close() で仕上げる (cancel() は捨てる)。

    コマ (PyAV の VideoFrame。どの形式でもよい) は 10bit (bits=12 なら 12bit) の YUV 4:2:2 にしてから hqx_enc で
    符号にする。形式の変換と符号にするのは workers 本のスレッドで並べて行う (C 版と FFmpeg の変換は GIL を手放す)。
    符号にしたものは順に、いったん簡単な AVI (path + ".part") に書き、close() で FFmpeg の正しい AVI
    (索引付き。2GB を超えても読める OpenDML) に入れ直す (符号にし直さないので、4K でも全体の 3% ほど)。
    write() は、先に渡したコマが workers + 2 を超えてたまると、古いものが符号になるまで待つ (4K の SDI 入力は 1 コマ
    33MB あるので、ためすぎない。workers + 2 で M1 の 4K 59.94fps に追いつく)。
    確かめてあるのは FFmpeg で読み戻せることだけで、EDIUS など Grass Valley の製品で読めるかは確かめていない。
    """

    QUALITY = 2   # 画質 (量子化の組の番号 0〜15。小さいほど細かい)。2 は 1080p 30fps で 150〜200 Mbps (hqx_enc の説明)

    def __init__(self, path, width, height, rate, bits=10, workers=None):
        import hqx_enc
        self.path, self.width, self.height, self.bits = path, width, height, bits
        self.pix = f"yuv422p{bits}le"
        self.codec = "HQX (C 版)" if hqx_enc._native() else "HQX (numpy 版。遅い)"
        self.workers = workers or max(1, min(8, os.cpu_count() or 1))
        self._part = path + ".part"
        self._raw = open(self._part, "wb")
        self._raw.write(hqx_enc.avi_header(width, height, float(rate)))
        self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="hqx")
        self._pending = deque()               # 符号にしている途中のコマ (古い順)
        self.written = 0

    def _encode(self, frame):
        import hqx_enc
        w, h, cw = frame.width, frame.height, (frame.width + 1) // 2
        if frame.format.name == "p210le" and self.bits == 10:
            # SDI 入力の 10bit 4:2:2 (Cb・Cr を交互に並べ、16 bit の上位に詰めたもの) は変換せずにそのまま読ませる
            # (変換すると 4K では 1 コマ数 ms かかり、59.94fps に追いつかずコマを捨てていた)
            y = np.frombuffer(frame.planes[0], np.uint16).reshape(h, -1)[:, :w]
            uv = np.frombuffer(frame.planes[1], np.uint16).reshape(h, -1)[:, :cw * 2]
            return hqx_enc.encode_yuv(y, uv[:, 0::2], uv[:, 1::2], 10, self.QUALITY, shift=6)
        if frame.format.name != self.pix:
            frame = frame.reformat(format=self.pix)
        planes = [np.frombuffer(p, np.uint16).reshape(h, p.line_size // 2)[:, :cols]
                  for p, cols in zip(frame.planes[:3], (w, cw, cw))]
        return hqx_enc.encode_yuv(*planes, self.bits, self.QUALITY)

    def write(self, frame):
        self._pending.append(self._pool.submit(self._encode, frame))
        self._flush(self.workers + 2)

    def _flush(self, keep):
        import hqx_enc
        while len(self._pending) > keep:
            self._raw.write(hqx_enc.avi_chunk(self._pending.popleft().result()))
            self.written += 1

    def close(self, keep_pending=True):
        """正しい AVI に入れ直して仕上げる。keep_pending なら残りのコマも書く。そうでなければ (途中で失敗したとき)
        符号にしている途中のコマは捨て、それまでに書けた分だけを残す (録画は撮り直せないので、全部は消さない)。"""
        try:
            if keep_pending:
                self._flush(0)
        finally:
            self._stop_pool()
        try:
            self._remux()
        finally:
            self._remove(self._part)

    def cancel(self):
        """書くのをやめて、書きかけ (一時ファイルと出来上がりのファイル) を消す。"""
        self._stop_pool()
        self._remove(self._part)
        self._remove(self.path)

    def _stop_pool(self):
        """まだ始まっていない符号化は取り消し、動いているものが終わるのを待って、一時ファイルを閉じる。"""
        self._pending.clear()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._raw.close()

    def _remux(self):
        """一時的な AVI の HQX のコマを、そのまま (符号にし直さず) FFmpeg の AVI に入れ直す。"""
        import av
        with av.open(self._part, format="avi") as src, av.open(self.path, "w", format="avi") as dst:
            ist = src.streams.video[0]
            ost = dst.add_stream_from_template(ist, opaque=True)
            for packet in src.demux(ist):
                if packet.dts is None:
                    continue
                packet.stream = ost
                dst.mux(packet)

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)
        except OSError:
            pass
