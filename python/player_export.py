"""開いている動画の書き出し: A-B 区間 (無ければ全体) の、画面で拡大している範囲を切り出して動画に書く。

形式は ProRes 422 HQ (.mov)、H.264 (.mp4)、HEVC (.mp4)、Grass Valley HQX (.avi)。
書き出しは裏のスレッドで行う (デコード・切り出し・拡大縮小・書き出しは FFmpeg の中で GIL を手放すので、
画面は止まらない)。切り出しと拡大縮小は FFmpeg のフィルター (crop / scale) で行う。音声は書かない。

書き出し方式の選び方と HQX の書き込みは、入力の録画と同じもの (player_encode) を使う。
"""
import threading
from fractions import Fraction

from player_core import YUV_FORMATS, VideoSource, unmarked_is_bt709
from player_encode import BT601, BT709, HqxWriter, encoder_candidates, open_first, output_path, remove_file

# 書き出しの種類: (保存の画面に出す名前, 拡張子, 種類)
EXPORT_FORMATS = [("ProRes 422 HQ", ".mov", "prores"), ("H.264", ".mp4", "h264"), ("HEVC", ".mp4", "hevc"),
                  ("Grass Valley HQX", ".avi", "hqx")]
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
    return output_path(path, (ext,))


def source_bits(pix_fmt):
    """デコード結果の形式のビット数 (知らない形式は名前から。p10 / p12 / p16 を含めばそのビット数)。"""
    if pix_fmt in YUV_FORMATS:
        return YUV_FORMATS[pix_fmt][3]
    for bits in (16, 12, 10):
        if f"p{bits}" in pix_fmt:
            return bits
    return 8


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
            bits = source_bits(self.src.pix_fmt)
            self.color = self._color()
            self.hqx = None
            if kind == "hqx":
                # 元が 12 bit 以上なら 12 bit、それ以外は 10 bit の 4:2:2 で符号にする
                self.hqx = HqxWriter(out_path, *size, self.rate, bits=12 if bits > 10 else 10)
                self.codec, self.pix = self.hqx.codec, self.hqx.pix
            else:
                candidates = encoder_candidates(kind, ten_bit=bits > 8)
                self.container, self.stream, self.codec, self.pix = open_first(
                    out_path, candidates, *size, self.rate, self.color)
        except Exception:
            self.src.close()
            raise
        self._thread = threading.Thread(target=self._run, name="exporter", daemon=True)

    def _color(self):
        """書き出す動画に付ける色の情報。元の動画に書いてあるものを引き継ぎ、無ければ画面と同じ見なし方
        (VideoSource.bt709) を書く。範囲はいつも映像範囲 (フル範囲の動画は _graph で映像範囲にする)。"""
        color = dict(BT709 if self.src.bt709 else BT601)
        for name in ("colorspace", "color_primaries", "color_trc"):
            value = int(getattr(self.src.stream.codec_context, name, 2) or 2)
            if value not in (0, 2):              # 0: RGB、2: 書いていない
                color[name] = value
        return color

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
        """切り出し → 拡大縮小と形式の変換、のフィルター。

        scale には色の規格と範囲をいつも明示する。任せると、BT.709 と書いてある動画の値が BT.601 のものに
        変換され、色が変わる。規格は元のまま (HQX の AVI には書けないので、読む側が大きさから推測する規格に
        合わせる: 720 行以上は BT.709、小さければ BT.601)、範囲は映像範囲にそろえる。
        """
        import av.filter
        x, y, w, h = self.crop
        graph = av.filter.Graph()
        nodes = [graph.add_buffer(width=frame.width, height=frame.height, format=frame.format.name,
                                  time_base=self.src.stream.time_base)]
        if (x, y, w, h) != (0, 0, frame.width, frame.height):
            nodes.append(graph.add("crop", f"{w}:{h}:{x}:{y}"))
        flags = "neighbor" if self.pixelated else "lanczos"
        matrix = {1: "bt709", 9: "bt2020", 10: "bt2020"}.get(self.color["colorspace"], "bt601")
        out_matrix = ("bt709" if unmarked_is_bt709(self.size[1]) else "bt601") if self.hqx else matrix
        nodes.append(graph.add("scale", f"{self.size[0]}:{self.size[1]}:flags={flags}"
                                        f":in_color_matrix={matrix}:out_color_matrix={out_matrix}"
                                        f":in_range={'full' if self.src.full_range else 'limited'}:out_range=limited"))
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
            for out in self._frames():
                if self.hqx:
                    self.hqx.write(out)
                    self.done = self.hqx.written
                    continue
                for packet in self.stream.encode(out):
                    self.container.mux(packet)
                self.done += 1
            if not self._cancel.is_set():
                if self.hqx:
                    self.hqx.close()             # 残りを書いて仕上げる
                    self.done = self.hqx.written
                else:
                    for packet in self.stream.encode():
                        self.container.mux(packet)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            try:
                if self.hqx and (self._cancel.is_set() or self.error):
                    self.hqx.cancel()
                elif not self.hqx:
                    self.container.close()
            except Exception as e:
                self.error = self.error or f"ファイルを閉じられません: {type(e).__name__}: {e}"
            self.src.close()
            if self._cancel.is_set() or self.error:
                remove_file(self.out_path)        # 書きかけは残さない (元の動画はあるので、書き出し直せる)
            self.finished = True
