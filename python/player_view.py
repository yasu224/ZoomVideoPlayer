"""動画の表示部分: 拡大縮小・パン・範囲選択・ミニマップ、CPU 描画と GPU (Qt Quick / QRhi) 描画。"""
import math
import os

import numpy as np
from player_core import SEMI, YUV_FORMATS, plane_sizes, texture_scale
from player_sdi import SEQUENCE, view_transform
from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QRectF, QSize, QSizeF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QRhi, QRhiBuffer, QRhiColorAttachment,
                           QRhiDepthStencilClearValue, QRhiDriverInfo, QRhiGraphicsPipeline, QRhiReadbackDescription,
                           QRhiReadbackResult, QRhiSampler, QRhiShaderResourceBinding, QRhiShaderStage, QRhiTexture,
                           QRhiTextureRenderTargetDescription, QRhiTextureSubresourceUploadDescription,
                           QRhiTextureUploadDescription, QRhiTextureUploadEntry, QRhiVertexInputAttribute,
                           QRhiVertexInputBinding, QRhiVertexInputLayout, QRhiViewport, QShader)
from PySide6.QtQuick import QQuickRhiItem, QQuickRhiItemRenderer, QQuickWindow
from PySide6.QtWidgets import QWidget

MAX_ZOOM = 64          # 全体表示に対する最大倍率
MINI_W = 220           # ミニマップの幅


class ViewBase:
    """表示部分の共通処理: 拡大縮小・パン・範囲選択・ミニマップ・バッジ。

    実際の描画は CpuView (Qt の CPU 描画、ウィジェット) と GpuWindow (Qt Quick / QRhi、専用ウィンドウ) が行う。
    """

    renderer = ""

    def _init_view(self):
        self.picture = None
        self.painted = 0          # 新しいフレームを描いた回数 (表示 fps の計測用)
        self.serial = 0           # set_picture のたびに増やす (スロットは使い回すため)
        self._painted_serial = None
        self.s, self.tx, self.ty = 1.0, 0.0, 0.0   # 画面座標 = 画像座標 * s + (tx, ty)
        self.history = []
        self.drag = None
        self.sel = None
        self.pixelated = False
        self.show_minimap = True
        self.stats_text = ""
        self.stats_warn = False
        self.placeholder = "動画ファイルをここにドロップ\nまたは「動画を開く」から選択"

    def area(self):
        return QRectF(0, 0, self.width(), self.height())

    # ---------- view math ----------
    def has_image(self):
        return self.picture is not None and self.width() > 0 and self.height() > 0

    def fit_scale(self):
        return min(self.width() / self.picture.w, self.height() / self.picture.h)

    def zoom_level(self):
        return self.s / self.fit_scale() if self.has_image() else 1.0

    def clamp(self):
        if not self.has_image():
            return
        W, H = self.width(), self.height()
        s0 = self.fit_scale()
        self.s = min(max(self.s, s0), s0 * MAX_ZOOM)
        cw, ch = self.picture.w * self.s, self.picture.h * self.s
        self.tx = (W - cw) / 2 if cw <= W else min(0.0, max(W - cw, self.tx))
        self.ty = (H - ch) / 2 if ch <= H else min(0.0, max(H - ch, self.ty))

    def push_history(self):
        self.history.append((self.s, self.tx, self.ty))
        del self.history[:-50]

    def reset(self, record=True):
        if not self.has_image():
            return
        if record and self.zoom_level() > 1.001:
            self.push_history()
        self.s = self.fit_scale()
        self.clamp()
        self.update()

    def undo(self):
        if not self.history:
            return self.reset(record=False)
        self.s, self.tx, self.ty = self.history.pop()
        self.clamp()
        self.update()

    def zoom_at(self, factor, mx, my):
        if not self.has_image():
            return
        vx, vy = (mx - self.tx) / self.s, (my - self.ty) / self.s
        self.s *= factor
        self.clamp()
        self.tx, self.ty = mx - vx * self.s, my - vy * self.s
        self.clamp()
        self.update()

    def zoom_center(self, factor):
        self.zoom_at(factor, self.width() / 2, self.height() / 2)

    def zoom_to_rect(self, r):
        ax, ay = (r.left() - self.tx) / self.s, (r.top() - self.ty) / self.s
        rw, rh = r.width() / self.s, r.height() / self.s
        if rw <= 0 or rh <= 0:
            return
        self.push_history()
        self.s = min(self.width() / rw, self.height() / rh)
        self.clamp()
        self.tx = self.width() / 2 - (ax + rw / 2) * self.s
        self.ty = self.height() / 2 - (ay + rh / 2) * self.s
        self.clamp()
        self.update()

    def set_picture(self, picture):
        old = self.picture
        self.picture = picture
        self.serial += 1
        if old is None or (old.w, old.h) != (picture.w, picture.h):
            self.history.clear()
            self.reset(record=False)
        self.update()

    def image_rect(self):
        return QRectF(self.tx, self.ty, self.picture.w * self.s, self.picture.h * self.s)

    def count_painted(self):
        if self.serial != self._painted_serial:
            self._painted_serial = self.serial
            self.painted += 1

    # ---------- minimap ----------
    def minimap_rect(self):
        if not (self.has_image() and self.show_minimap and self.zoom_level() > 1.001):
            return None
        mh = MINI_W * self.picture.h / self.picture.w
        return QRectF(self.width() - MINI_W - 12, self.height() - mh - 12, MINI_W, mh)

    def center_on_minimap(self, pos, rect):
        k = self.picture.w / rect.width()
        cx, cy = (pos.x() - rect.left()) * k, (pos.y() - rect.top()) * k
        self.tx = self.width() / 2 - cx * self.s
        self.ty = self.height() / 2 - cy * self.s
        self.clamp()
        self.update()

    # ---------- mouse ----------
    def mousePressEvent(self, e):
        if not self.has_image():
            return
        pos = e.position()
        mini = self.minimap_rect()
        if mini and mini.contains(pos) and e.button() == Qt.LeftButton:
            self.drag = ("mini", mini)
            self.center_on_minimap(pos, mini)
            return
        pan = e.button() in (Qt.RightButton, Qt.MiddleButton) or (
            e.button() == Qt.LeftButton and e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier))
        if pan:
            self.drag = ("pan", pos, self.tx, self.ty)
            self.setCursor(Qt.ClosedHandCursor)
        elif e.button() == Qt.LeftButton:
            self.drag = ("select", pos)

    def mouseMoveEvent(self, e):
        if not self.drag:
            return
        pos = e.position()
        kind = self.drag[0]
        if kind == "mini":
            self.center_on_minimap(pos, self.drag[1])
        elif kind == "pan":
            _, start, tx, ty = self.drag
            self.tx, self.ty = tx + pos.x() - start.x(), ty + pos.y() - start.y()
            self.clamp()
            self.update()
        else:
            self.sel = QRectF(self.drag[1], pos).normalized()
            self.update()

    def mouseReleaseEvent(self, e):
        if self.drag and self.drag[0] == "select" and self.sel is not None:
            if self.sel.width() > 8 and self.sel.height() > 8:
                self.zoom_to_rect(self.sel)
        self.drag = None
        self.sel = None
        self.unsetCursor()
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.reset()

    def wheelEvent(self, e):
        if self.has_image():
            pos = e.position()
            self.zoom_at(math.exp(e.angleDelta().y() * 0.0015), pos.x(), pos.y())

    def pinch(self, e):
        """トラックパッドのピンチ (macOS) で拡大縮小する。扱ったら True。"""
        if e.type() != QEvent.NativeGesture or e.gestureType() != Qt.ZoomNativeGesture:
            return False
        if self.has_image():
            pos = e.position()
            self.zoom_at(max(0.2, 1.0 + e.value()), pos.x(), pos.y())
        return True

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.clamp()

    # ---------- overlays ----------
    def draw_placeholder(self, p):
        """動画を開く前の画面: 真ん中に MARY のロゴ (控えめな色) と、開き方の案内。"""
        from player_brand import draw_logo
        area = self.area()
        logo_h = max(20.0, min(56.0, area.height() * 0.08))
        logo = QRectF(area.left(), area.center().y() - logo_h * 1.9, area.width(), logo_h)
        draw_logo(p, logo, "#3a414c")
        p.setPen(QColor("#9aa1ab"))
        p.drawText(QRectF(area.left(), logo.bottom() + logo_h * 0.6, area.width(), area.height()),
                   Qt.AlignHCenter | Qt.AlignTop, self.placeholder)

    def overlay_parts(self, mini, fm):
        """画像に重ねるもの (選択枠・倍率・統計・ミニマップの枠と影) を、重ねる順に
        [(名前, 描く範囲, 中身を表す値, 描く関数)] で返す。GPU 描画は範囲ごとに小さな画像にし、範囲と値が
        変わったものだけを描き直して送る。fm は文字の大きさ (QFontMetrics)。
        ミニマップの絵は各ビューが先に描く。"""
        parts = []
        if self.sel is not None:
            sel = QRectF(self.sel)
            parts.append(("sel", sel.adjusted(-1, -1, 1, 1), sel.getRect(), lambda p: self._draw_selection(p, sel)))
        zoom = f"{self.zoom_level():.2f}x"
        parts.append(self._badge("zoom", fm, zoom, left=True))
        if self.stats_text:
            parts.append(self._badge("stats", fm, self.stats_text, left=False, warn=self.stats_warn))
        if mini:
            vis = self._minimap_visible(mini)
            key = tuple(round(v, 2) for v in vis.getRect())
            parts.append(("mini", mini.adjusted(-1, -1, 1, 1), key, lambda p: self._draw_minimap(p, mini, vis)))
        return parts

    def _draw_selection(self, p, sel):
        p.setPen(QPen(QColor("#4da3ff"), 1, Qt.DashLine))
        p.setBrush(QColor(77, 163, 255, 38))
        p.drawRect(sel)

    def _minimap_visible(self, mini):
        """ミニマップの上で、いま画面に見えている範囲。"""
        iw, ih = self.picture.w, self.picture.h
        k = mini.width() / iw
        vis = QRectF(max(0.0, -self.tx / self.s) * k, max(0.0, -self.ty / self.s) * k,
                     min(iw, self.width() / self.s) * k, min(ih, self.height() / self.s) * k)
        return vis.translated(mini.topLeft())

    def _draw_minimap(self, p, mini, vis):
        shade = QColor(0, 0, 0, 115)
        p.fillRect(QRectF(mini.left(), mini.top(), mini.width(), vis.top() - mini.top()), shade)
        p.fillRect(QRectF(mini.left(), vis.bottom(), mini.width(), mini.bottom() - vis.bottom()), shade)
        p.fillRect(QRectF(mini.left(), vis.top(), vis.left() - mini.left(), vis.height()), shade)
        p.fillRect(QRectF(vis.right(), vis.top(), mini.right() - vis.right(), vis.height()), shade)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#4da3ff"), 2))
        p.drawRect(vis.adjusted(1, 1, -1, -1))
        p.setPen(QPen(QColor("#555"), 1))
        p.drawRect(mini)

    def _badge(self, name, fm, text, left, warn=False):
        """左上か右上に出す文字の、overlay_parts の 1 つ分。"""
        lines = text.split("\n")
        w = max(fm.horizontalAdvance(line) for line in lines) + 16
        h = fm.height() * len(lines) + 8
        box = QRectF(12 if left else self.width() - w - 12, 12, w, h)

        def paint(p):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 155))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(QColor("#ffb84d") if warn else QColor("#e6e8eb"))
            p.drawText(box.adjusted(8, 4, -8, -4), (Qt.AlignLeft if left else Qt.AlignRight) | Qt.AlignVCenter, text)
        return name, box, (text, warn), paint


class CpuView(ViewBase, QWidget):
    """Qt の CPU 描画で表示する (GPU 描画が使えない PC 向け)。フレームは BGRA。"""

    renderer = "CPU描画"
    pixel_format = "bgra"

    def __init__(self):
        super().__init__()
        self._init_view()
        self.setMinimumSize(320, 180)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def event(self, e):
        return True if self.pinch(e) else super().event(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.area(), Qt.black)
        if not self.has_image():
            return self.draw_placeholder(p)
        image = self.picture.image
        # 見えている範囲だけを切り出して描く (高倍率でも軽い)
        iw, ih = self.picture.w, self.picture.h
        x0 = max(0, math.floor(-self.tx / self.s))
        y0 = max(0, math.floor(-self.ty / self.s))
        x1 = min(iw, math.ceil((self.width() - self.tx) / self.s))
        y1 = min(ih, math.ceil((self.height() - self.ty) / self.s))
        src = QRectF(x0, y0, x1 - x0, y1 - y0)
        dst = QRectF(x0 * self.s + self.tx, y0 * self.s + self.ty, src.width() * self.s, src.height() * self.s)
        p.setRenderHint(QPainter.SmoothPixmapTransform, not self.pixelated)
        p.drawImage(dst, image, src)
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.count_painted()
        mini = self.minimap_rect()
        if mini:
            p.drawImage(mini, image)
        for *_, paint in self.overlay_parts(mini, p.fontMetrics()):
            paint(p)


# YUV と RGB の変換式を決める、明るさ Y に占める R と B の割合
LUMA_WEIGHTS = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114), "bt2020": (0.2627, 0.0593)}


def yuv_matrix(name, full_range, bits=8):
    """YUV → RGB の係数 (列ごと = Y, U, V の寄与。シェーダーの mat3 と同じ列優先) とオフセット。

    name は変換式の名前 (LUMA_WEIGHTS)。値は「bits ビットの最大値を 1」とした 0〜1 で受け取る (シェーダーで scale を掛けた後)。
    """
    kr, kb = LUMA_WEIGHTS[name]
    u, v = 2 * (1 - kb), 2 * (1 - kr)
    cols = [(1, 1, 1), (0, -u * kb / (1 - kr - kb), u), (v, -v * kr / (1 - kr - kb), 0)]
    top = (1 << bits) - 1
    unit = 1 << (bits - 8)          # 8bit の 1 段階が何段階か (10bit なら 4)
    if full_range:
        ys, cs, offset = 1.0, 1.0, (0.0, 128 * unit / top, 128 * unit / top)
    else:   # 映像用の狭い範囲 (8bit で Y 16-235, UV 16-240)
        ys, cs = top / (219 * unit), top / (224 * unit)
        offset = (16 * unit / top, 128 * unit / top, 128 * unit / top)
    m = [c * ys for c in cols[0]] + [c * cs for c in cols[1]] + [c * cs for c in cols[2]]
    return np.array(m, np.float32), offset


# 自動WB
WB_BANDS = 12          # 明るさ (G) で分ける段の数
WB_SLOPE = (0.5, 2.0)  # 色ごとの倍率の範囲
WB_SHIFT = 0.25        # 色ごとのずれ (黒の浮き・沈み) の範囲
WB_WHITE = 0.9         # 明るい部分 (G の上から 1%) をここまで持ち上げる (暗いカメラの映像を明るくする)
WB_BRIGHT = 3.0        # 明るさの倍率の上限 (暗くはしない)


def white_balance(samples, matrix, full_range, bits=8):
    """白と黒の色の崩れと暗さを直す、R・G・B それぞれの (倍率, ずれ) を求める。補正は c' = 倍率 × c + ずれ。

    「どの明るさの部分も、平均すれば灰色のはず」とみなす。画素を G の明るさで段に分け、各段の平均の
    R と B が G にそろうような 1 次式を、画素の多い段を重く見て求める。倍率だけでなくずれも直すので、
    暗い部分ほど青い (黒が色づいている) カメラも、白と黒の両方がそろう。
    露出が低く暗いカメラ向けに、明るい部分 (G の上から 1%) が WB_WHITE になるよう全体を明るくもする。
    samples は yuv_samples の (Y, Cb, Cr) の並び。明るさの幅が狭すぎて求められないときは None。
    """
    m, offset = yuv_matrix(matrix, full_range, bits)
    rgb = (samples - np.array(offset, np.float32)) @ m.reshape(3, 3)     # 各画素の R, G, B
    bright = float(np.clip(WB_WHITE / max(float(np.percentile(rgb[:, 1], 99)), 1e-3), 1.0, WB_BRIGHT))
    rgb = rgb[rgb.max(1) < 0.98]           # 白飛びした画素は色が分からない
    if len(rgb) < 200:
        return None
    band = np.minimum((np.clip(rgb[:, 1], 0, None) * WB_BANDS).astype(int), WB_BANDS - 1)
    count = np.bincount(band, minlength=WB_BANDS)
    use = count >= max(20, len(rgb) * 0.005)
    if use.sum() < 3:
        return None
    means = np.stack([np.bincount(band, rgb[:, c], WB_BANDS)[use] for c in range(3)], -1) / count[use, None]
    if means[:, 1].max() - means[:, 1].min() < 0.1:
        return None
    gains, shifts = [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
    for c in (0, 2):
        # 段の平均で c ≈ s × G + k。補正はその逆 (c - k) / s
        s, k = np.polyfit(means[:, 1], means[:, c], 1, w=np.sqrt(count[use]))
        s, k = float(np.clip(s, *WB_SLOPE)), float(np.clip(k, -WB_SHIFT, WB_SHIFT))
        gains[c], shifts[c] = 1 / s, -k / s
    return tuple(g * bright for g in gains), tuple(k * bright for k in shifts)


def apply_white_balance(matrix, offset, wb):
    """YUV → RGB の係数とオフセットに、自動WB の (倍率, ずれ) を入れる (シェーダーは変えずに済む)。

    倍率は係数の行に掛ける。ずれ k は RGB に足す代わりに、同じだけ YUV のオフセットから引く:
    M' (yuv - offset) + k = M' (yuv - (offset - M'⁻¹ k))。
    """
    if not wb:
        return matrix, offset
    gains, shifts = wb
    m = (matrix.reshape(3, 3) * np.array(gains, np.float32)).reshape(-1)
    shift = np.linalg.solve(m.reshape(3, 3).T.astype(np.float64), np.array(shifts))
    return m.astype(np.float32), tuple(float(o - d) for o, d in zip(offset, shift))


def picture_key(pic):
    """どのコマかを表す印。共有メモリのスロットは使い回すので、配列と時刻の組で見分ける。

    同じスロットに同じ時刻のコマが入るのはループで同じコマに戻ったときだけで、中身も同じ。
    """
    return (id(pic.data), pic.t)


# ---------- GPU 描画 (Qt Quick / QRhi) ----------
#
# 映像は Qt Quick のウィンドウ (GpuWindow) の中の QQuickRhiItem (VideoItem) に描く。Qt の QRhi を通すので、
# macOS では Metal、Windows では Direct3D で直接描く (環境変数 QSG_RHI_BACKEND=opengl などで変えられる)。
# 描画は GUI のスレッドで行う (QSG_RENDER_LOOP=basic)。描画用のスレッドに分けると、Python の処理が
# 2 つのスレッドで GIL を取り合ううえ、書き換えの知らせ (frameSwapped) の直後に次のコマを選ぶ流れ
# (player_vsync) が崩れるため。環境変数は最初の Qt Quick のウィンドウを作る前に読まれる。
os.environ.setdefault("QSG_RENDER_LOOP", "basic")

SDI_COLLECT_MS = 10    # 停止中など書き換えが来ないときに、SDI 用に描いた絵の読み出しを頼むまでの待ち
SDI_TARGETS = 4        # SDI 用に描く先の数 (描いたもの・読み出し中・送っている途中のものがあるため)
ORPHAN_RENDERS = 8     # 手放した読み出しの受け皿を持っておく描画の回数 (Qt の同時に進む書き換えは 2〜3 回)
FLOAT = 4
PRELOAD_GIVE_UP = 4    # 先に送ったコマがこの回数続けて使われなかったら、先に送るのを控える
PRELOAD_RETRY = 30     # 控えている間も、この回数に 1 回は送ってみる (当たるようになったら戻す)

RHI_NAMES = {
    QRhi.Implementation.Metal: "Metal",
    QRhi.Implementation.D3D11: "Direct3D 11",
    QRhi.Implementation.D3D12: "Direct3D 12",
    QRhi.Implementation.Vulkan: "Vulkan",
    QRhi.Implementation.OpenGLES2: "OpenGL",
}
# テクスチャの 1 テクセルのバイト数 → 包む QImage の形式 (中身は解釈させず、バイト列のまま渡すため)
WRAP_FORMATS = {1: QImage.Format_Grayscale8, 2: QImage.Format_Grayscale16, 4: QImage.Format_RGBA8888}
VS = QRhiShaderResourceBinding.StageFlag.VertexStage
FS = QRhiShaderResourceBinding.StageFlag.FragmentStage


def load_shader(name):
    """assets/shaders の .qsb (tools/build_shaders.py で作ったもの) を読む。"""
    from player_brand import asset_path
    with open(asset_path(os.path.join("shaders", name + ".qsb")), "rb") as f:
        shader = QShader.fromSerialized(f.read())
    if not shader.isValid():
        raise RuntimeError(f"シェーダーを読めません: {name}")
    return shader


def gpu_wanted():
    """GPU 描画を試すか (実際に使えるかは GpuWindow が描き始めるときに確かめる)。
    環境変数 ZVP_RENDERER=cpu で CPU 描画を強制できる。"""
    return os.environ.get("ZVP_RENDERER", "").lower() != "cpu"


def ndc_rect(rect, width, height):
    """画面上の rect (論理ピクセル) を、正規化デバイス座標の (x0, y0, x1, y1) に (y は上が +)。"""
    return (rect.left() / width * 2 - 1, 1 - rect.top() / height * 2,
            rect.right() / width * 2 - 1, 1 - rect.bottom() / height * 2)


def mat4_from3(matrix):
    """列優先の 3x3 (9 個) を、シェーダーの mat4 (std140、列ごとに vec4) に並べる。"""
    m = np.zeros((4, 4), np.float32)
    m[:3, :3] = np.asarray(matrix, np.float32).reshape(3, 3)
    m[3, 3] = 1
    return m.reshape(-1)


def video_uniforms(corr, matrix, offset, scale, semi, rect):
    """video.vert / video.frag の一様変数 (std140、176 バイト)。"""
    return np.concatenate([corr, mat4_from3(matrix), np.array([*offset, 0], np.float32),
                           np.array([scale, semi, 0, 0], np.float32), np.array(rect, np.float32)]).astype(np.float32)


def sdi_uniforms(matrix, offset, scale, semi, stage, out_w, out_h, codes_w, xform, direct=False):
    """sdi.frag の一様変数 (std140、128 バイト)。direct: v210 のコード値を 2 回目の中で求める。"""
    return np.concatenate([mat4_from3(matrix), np.array([*offset, 0], np.float32),
                           np.array([scale, semi, stage, 1.0 if direct else 0.0], np.float32),
                           np.array([out_w, out_h, codes_w, out_h], np.float32),
                           np.array(xform, np.float32)]).astype(np.float32)


class TextureSet:
    """Y / U / V (色差を交互に並べた形式は Y / CbCr) のテクスチャと、いま入っているコマ (key) と形 (layout)。"""

    def __init__(self):
        self.textures = []
        self.layout = None
        self.key = None
        self.srbs = {}          # このテクスチャを使う QRhiShaderResourceBindings (作り置き)

    def release(self):
        for t in self.textures:
            t.destroy()
        for s in self.srbs.values():
            s.destroy()
        self.textures, self.srbs = [], {}


class SdiTarget:
    """SDI 用に描く先 1 つ (RGBA8 のテクスチャ)。描く → 読み出しを頼む → 受け取って送る → 空き。"""

    __slots__ = ("tex", "rt", "rpd", "width", "height", "state", "result", "out", "tag", "repeat", "data")

    def __init__(self, rhi, width, height):
        self.width, self.height = width, height
        self.tex = rhi.newTexture(QRhiTexture.RGBA8, QSize(width, height), 1, QRhiTexture.RenderTarget)
        self.tex.create()
        self.rt = rhi.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(self.tex)))
        self.rpd = self.rt.newCompatibleRenderPassDescriptor()
        self.rt.setRenderPassDescriptor(self.rpd)
        self.rt.create()
        self.state = "free"      # free / drawn / reading / sending
        self.result = self.out = self.tag = self.data = None
        self.repeat = 1

    def release(self):
        self.rt.destroy()
        self.rpd.destroy()
        self.tex.destroy()


class VideoRenderer(QQuickRhiItemRenderer):
    """VideoItem の中身を描く。描画は GUI のスレッドで行うので、GpuWindow の状態をそのまま読む。"""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.ready = False
        self.front = 0          # いま表示しているコマが入っている組
        self._keep = []         # 送る途中のテクスチャの元データ (QImage と配列)。この書き換えの間は残す
        self._first = None      # 最初の書き換えで送るもの (頂点など)
        self.sdi_targets = []   # SdiTarget (いまの SDI の大きさのもの)
        self.sdi_codes = None   # v210 の 1 回目の書く先 (テクスチャ, 描く先, その記述子, 幅, 高さ, 世代)
        self.sdi_drawn = None   # 描いて、まだ読み出しを頼んでいない SdiTarget (次の書き換えで頼む)
        self.sdi_pending = []   # 読み出しを頼んで、まだ受け取っていない SdiTarget (古い順)
        self.sdi_done = []      # 送り終えた SdiTarget (送るスレッドが足す。次の書き換えで空きに戻す)
        self.sdi_ps = {}        # SDI 用のパイプライン (描く先の形式ごと)
        self._uniforms = {}     # 一様変数のバッファごとの、最後に送った中身 (変わらなければ送らない)
        self._preloaded = None  # 先に送って、まだ使われていないコマの印 (picture_key)
        self._preload_misses = 0    # 先に送ったコマが続けて使われなかった回数
        self._preload_skips = 0     # 控えている間に、送らなかった回数
        self._rhi = None        # 資源を作った QRhi (作り直されたら資源も作り直す)
        self._renders = 0       # 描いた回数 (手放した読み出しの受け皿を持っておく長さを数える)
        # 読み出しを頼んだまま使わなくなった受け皿 (QRhiReadbackResult, 手放した回)。Qt が後で結果を書き込むので、
        # すぐ捨てると消えたメモリに書かれる。届くか、十分な回数 (ORPHAN_RENDERS) 描くまで持っておく
        self._orphans = []

    # ---------- 準備 ----------
    def initialize(self, cb):
        """描く先が変わるたび (大きさが変わったときなど) に呼ばれる。資源は最初の 1 回だけ作るが、
        QRhi 自体が作り直されたとき (Windows でドライバが再起動したときなど) は、古い QRhi の資源を
        使えないので作り直す。"""
        rhi = self.rhi()
        if self.ready and rhi is self._rhi:
            return
        if self.ready:
            self._forget_resources()
        try:
            self._create()
            self._rhi = rhi
            self.ready = True
            self.view._on_initialized(rhi)
        except Exception as e:
            self.view.fail(f"{type(e).__name__}: {e}")

    def _forget_resources(self):
        """古い QRhi で作ったものを手放す (古い QRhi と一緒に片付いている)。描き直しで作り直す。"""
        self.ready = False
        self.front = 0
        self.sdi_targets, self.sdi_codes, self.sdi_drawn, self.sdi_pending, self.sdi_done = [], None, None, [], []
        self.sdi_ps, self._uniforms, self._preloaded, self._orphans = {}, {}, None, []
        self.view._sdi_key = None

    def _create(self):
        rhi = self.rhi()
        if rhi is None:
            raise RuntimeError("Qt の描画 (QRhi) を使えません")
        info = rhi.driverInfo()
        name = bytes(info.deviceName).decode(errors="replace")
        if info.deviceType == QRhiDriverInfo.CpuDevice or "Basic Render" in name or "llvmpipe" in name.lower():
            raise RuntimeError(f"ソフトウェアの描画です ({name})")
        for fmt in (QRhiTexture.R8, QRhiTexture.R16, QRhiTexture.RG8, QRhiTexture.RG16, QRhiTexture.RGBA8):
            if not rhi.isTextureFormatSupported(fmt):
                raise RuntimeError(f"テクスチャの形式 {fmt.name} を使えません")
        self.vbuf = rhi.newBuffer(QRhiBuffer.Immutable, QRhiBuffer.VertexBuffer, 8 * FLOAT)
        self.vbuf.create()
        self.ubufs = []
        for _ in range(3):          # 映像、ミニマップ、文字や枠
            b = rhi.newBuffer(QRhiBuffer.Dynamic, QRhiBuffer.UniformBuffer, 256)
            b.create()
            self.ubufs.append(b)
        self.sdi_ubufs = []         # SDI の 1 回目 (2vuy / v210 のコード値)、2 回目 (v210 に詰める)
        for _ in range(2):
            b = rhi.newBuffer(QRhiBuffer.Dynamic, QRhiBuffer.UniformBuffer, 256)
            b.create()
            self.sdi_ubufs.append(b)
        self.samplers = {}
        for nearest in (False, True):
            f = QRhiSampler.Nearest if nearest else QRhiSampler.Linear
            s = rhi.newSampler(f, f, QRhiSampler.None_, QRhiSampler.ClampToEdge, QRhiSampler.ClampToEdge)
            s.create()
            self.samplers[nearest] = s
        # 使わない所に付ける 1×1 のテクスチャ (色差を交互に並べた形式の V など)
        self.dummy = rhi.newTexture(QRhiTexture.R8, QSize(1, 1))
        self.dummy.create()
        self.sets = [TextureSet(), TextureSet()]
        self.overlays = {}          # 重ねる画像の名前 → (テクスチャ, シェーダーの入力, 送った画像の cacheKey)

        rpd = self.renderTarget().renderPassDescriptor()
        layout = QRhiVertexInputLayout()
        layout.setBindings([QRhiVertexInputBinding(2 * FLOAT)])
        layout.setAttributes([QRhiVertexInputAttribute(0, 0, QRhiVertexInputAttribute.Float2, 0)])
        self.layout = layout

        srb = self._video_srb_for([self.dummy] * 3, False, self.ubufs[0])
        self.video_ps = self._pipeline("video", srb, rpd)
        self._layout_srbs = [srb]
        ov = rhi.newShaderResourceBindings()
        ov.setBindings([QRhiShaderResourceBinding.uniformBuffer(0, VS, self.ubufs[2]),
                        QRhiShaderResourceBinding.sampledTexture(1, FS, self.dummy, self.samplers[True])])
        ov.create()
        self._layout_srbs.append(ov)
        blend = QRhiGraphicsPipeline.TargetBlend()
        blend.enable = True
        blend.srcColor = QRhiGraphicsPipeline.One
        blend.dstColor = QRhiGraphicsPipeline.OneMinusSrcAlpha
        blend.srcAlpha = QRhiGraphicsPipeline.One
        blend.dstAlpha = QRhiGraphicsPipeline.OneMinusSrcAlpha
        self.overlay_ps = self._pipeline("overlay", ov, rpd, blend)
        # v210 の 1 回目 (コード値) を書く浮動小数点のテクスチャ。使えない環境 (OpenGL 2.1 など) では
        # 2 回目の中でコード値も求める (sdi.frag の params.w)
        self.sdi_codes_ok = rhi.isTextureFormatSupported(QRhiTexture.RGBA16F)
        try:
            self.sdi_shaders = (load_shader("sdi.vert"), load_shader("sdi.frag"))
        except Exception as e:      # SDI 出力が使えないだけで、画面の表示は続ける
            print(f"SDI 出力用のシェーダーを用意できません: {e}")
            self.sdi_shaders = None

        u = rhi.nextResourceUpdateBatch()
        u.uploadStaticBuffer(self.vbuf, np.array([0, 0, 1, 0, 0, 1, 1, 1], np.float32).tobytes())
        u.uploadTexture(self.dummy, QImage(1, 1, QImage.Format_Grayscale8))
        self.corr = np.array(rhi.clipSpaceCorrMatrix().data(), np.float32)
        u.updateDynamicBuffer(self.ubufs[2], 0, self.corr.nbytes, self.corr.tobytes())
        self._first = u

    def _set_uniforms(self, u, buf, values):
        """一様変数のバッファ buf の中身を values (float32 の配列) にする。前と同じなら送らない。

        Dynamic のバッファは送った中身を Qt が書き換えのたびに引き継ぐので、送らなくても前の値のまま。
        再生中は拡大が変わらない限り同じ値なので、毎回送らずに済む。
        """
        data = values.tobytes()
        if self._uniforms.get(id(buf)) != data:
            u.updateDynamicBuffer(buf, 0, len(data), data)
            self._uniforms[id(buf)] = data

    def _pipeline(self, name, srb, rpd, blend=None, vert=None, frag=None):
        rhi = self.rhi()
        ps = rhi.newGraphicsPipeline()
        ps.setTopology(QRhiGraphicsPipeline.TriangleStrip)
        ps.setShaderStages([QRhiShaderStage(QRhiShaderStage.Vertex, vert or load_shader(name + ".vert")),
                            QRhiShaderStage(QRhiShaderStage.Fragment, frag or load_shader(name + ".frag"))])
        if blend is not None:
            ps.setTargetBlends([blend])
        ps.setVertexInputLayout(self.layout)
        ps.setShaderResourceBindings(srb)
        ps.setRenderPassDescriptor(rpd)
        if not ps.create():
            raise RuntimeError(f"描画のパイプラインを作れません ({name})")
        return ps

    def _video_srb_for(self, textures, nearest, ubuf, codes=None):
        srb = self.rhi().newShaderResourceBindings()
        s = self.samplers[nearest]
        bindings = [QRhiShaderResourceBinding.uniformBuffer(0, VS | FS, ubuf)]
        bindings += [QRhiShaderResourceBinding.sampledTexture(1 + n, FS, t, s) for n, t in enumerate(textures)]
        if codes is not None:
            bindings.append(QRhiShaderResourceBinding.sampledTexture(4, FS, codes, self.samplers[True]))
        srb.setBindings(bindings)
        srb.create()
        return srb

    def _srb(self, index, key, ubuf, codes=None):
        """テクスチャの組 index を読む作り置きの QRhiShaderResourceBindings。"""
        tset = self.sets[index]
        srb = tset.srbs.get(key)
        if srb is None:
            textures = list(tset.textures)
            if len(textures) == 2:          # 色差を交互に並べた形式 (V は使わない)
                textures.append(self.dummy)
            srb = self._video_srb_for(textures, self.view.pixelated, ubuf, codes)
            tset.srbs[key] = srb
        return srb

    # ---------- テクスチャ ----------
    def _upload(self, pic, tset, u):
        """コマの各プレーンを tset のテクスチャへ送る (u に積む)。10/12bit は 16bit。

        プレーンはコピーせずに QImage で包んで渡す。Qt がこの書き換えのうちに GPU へ送る用の
        メモリへ写すので、元のメモリ (共有メモリのスロット) はこの書き換えが終われば使わない。
        Y・U・V の形式は 3 枚。色差を交互に並べた形式は 2 枚で、2 枚目は Cb を r、Cr を g とする
        2 チャンネルのテクスチャにする (シェーダーの semi)。
        """
        rhi = self.rhi()
        bps = YUV_FORMATS[pic.fmt][2]
        semi = pic.fmt in SEMI
        layout = (pic.fmt, pic.w, pic.h)
        sizes = plane_sizes(pic.fmt, pic.w, pic.h)
        if tset.layout != layout:
            tset.release()
            for n, (cols, rows) in enumerate(sizes):
                two = semi and n == 1
                fmt = (QRhiTexture.RG8 if two else QRhiTexture.R8) if bps == 1 else \
                      (QRhiTexture.RG16 if two else QRhiTexture.R16)
                t = rhi.newTexture(fmt, QSize(cols // (2 if two else 1), rows))
                if not t.create():
                    raise RuntimeError("テクスチャを作れません")
                tset.textures.append(t)
            tset.layout = layout
        raw = pic.data.reshape(-1)
        offset = 0
        for n, (tex, (cols, rows)) in enumerate(zip(tset.textures, sizes)):
            channels = 2 if semi and n == 1 else 1
            nbytes = cols * rows * bps
            plane = raw[offset:offset + nbytes]
            img = QImage(plane, cols // channels, rows, cols * bps, WRAP_FORMATS[bps * channels])
            self._keep.append((img, plane))
            u.uploadTexture(tex, QRhiTextureUploadDescription(
                QRhiTextureUploadEntry(0, 0, QRhiTextureSubresourceUploadDescription(img))))
            offset += nbytes
        tset.key = picture_key(pic)

    def _textures_for(self, pic, u):
        """pic が入っているテクスチャの組を返す。先に送ってなければ、今の表でない組へ送る。"""
        v = self.view
        key = picture_key(pic)
        if self.sets[self.front].key == key:        # 同じコマの描き直し (拡大や文字の更新)
            return self.front
        if self._preloaded is not None:             # 先に送ったコマが使われたか
            self._preload_misses = 0 if self._preloaded == key else self._preload_misses + 1
            self._preloaded = None
        back = 1 - self.front
        if self.sets[back].key == key:
            v.preload_hits += 1
        else:
            self._upload(pic, self.sets[back], u)
            v.preload_misses += 1
        return back

    def _preload(self, cb):
        """次に表示するコマを裏の組へ先に送っておく (次の書き換えでは描くだけで済む)。

        動画の fps が画面の Hz より高いと、届いた次のコマが次の書き換えでは飛ばされて使われないことがある
        (デコード側の間引きが効くかは fps と Hz の組み合わせによる)。そのまま送ると 1 コマに 2 回送ることになり、
        4K 10bit では 1 回 5 ms ほど GUI のスレッドを使う。続けて外れたら控え、ときどき試して当たれば戻す。
        """
        v = self.view
        nxt = v.next_picture() if v.next_picture else None
        if nxt is None or nxt.fmt not in YUV_FORMATS:
            return
        key = picture_key(nxt)
        back = 1 - self.front
        if self.sets[back].key == key or self.sets[self.front].key == key:
            return
        if self._preload_misses >= PRELOAD_GIVE_UP:
            self._preload_skips += 1
            if self._preload_skips % PRELOAD_RETRY:
                return
        self._preloaded = key
        u = self.rhi().nextResourceUpdateBatch()
        self._upload(nxt, self.sets[back], u)
        cb.resourceUpdate(u)

    def _overlay(self, name, image, u):
        """重ねる画像 (GpuWindow.overlay_images の 1 つ) を、変わったときだけテクスチャへ送る。使うシェーダーの
        入力を返す。名前ごとにテクスチャを持ち、大きさが変わったら作り直す。"""
        tex, srb, key = self.overlays.get(name, (None, None, None))
        if key == image.cacheKey():
            return srb
        if tex is None or tex.pixelSize() != image.size():
            if tex is not None:
                tex.destroy()
                srb.destroy()
            tex = self.rhi().newTexture(QRhiTexture.RGBA8, image.size())
            tex.create()
            srb = self.rhi().newShaderResourceBindings()
            srb.setBindings([QRhiShaderResourceBinding.uniformBuffer(0, VS, self.ubufs[2]),
                             QRhiShaderResourceBinding.sampledTexture(1, FS, tex, self.samplers[True])])
            srb.create()
        self._keep.append(image)
        u.uploadTexture(tex, image)
        self.overlays[name] = (tex, srb, image.cacheKey())
        return srb

    # ---------- 描く ----------
    def synchronize(self, item):
        pass

    def render(self, cb):
        if not self.ready or self.view.failed:
            return
        try:
            self._render(cb)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.view.fail(f"{type(e).__name__}: {e}")
        finally:
            self._keep.clear()

    def _render(self, cb):
        v = self.view
        rhi = self.rhi()
        self._renders += 1
        if self._orphans:
            self._orphans = [(r, n) for r, n in self._orphans
                             if r.data.isEmpty() and self._renders - n < ORPHAN_RENDERS]
        u = rhi.nextResourceUpdateBatch()
        if self._first is not None:
            u.merge(self._first)
            self._first.release()
            self._first = None
        rt = self.renderTarget()
        size = rt.pixelSize()
        W, H = max(1, v.width()), max(1, v.height())
        has = v.has_image() and v.picture.fmt in YUV_FORMATS
        mini = v.minimap_rect() if has else None
        if has:
            pic = v.picture
            self.front = self._textures_for(pic, u)
            bits = YUV_FORMATS[pic.fmt][3]
            matrix, offset = v.color_matrix(bits)
            scale, semi = texture_scale(pic.fmt), 1.0 if pic.fmt in SEMI else 0.0
            nearest = v.pixelated
            self._set_uniforms(u, self.ubufs[0],
                               video_uniforms(self.corr, matrix, offset, scale, semi, ndc_rect(v.image_rect(), W, H)))
            srbs = [self._srb(self.front, ("main", nearest), self.ubufs[0])]
            if mini:
                self._set_uniforms(u, self.ubufs[1],
                                   video_uniforms(self.corr, matrix, offset, scale, semi, ndc_rect(mini, W, H)))
                srbs.append(self._srb(self.front, ("mini", nearest), self.ubufs[1]))
        images = v.overlay_images(mini, size, has)
        overlays = [(self._overlay(name, image, u), x, y, image) for name, image, x, y in images]
        for name in self.overlays.keys() - {name for name, *_ in images}:     # もう出さないもの
            tex, srb, _ = self.overlays.pop(name)
            srb.destroy()
            tex.destroy()
        if self.sdi_drawn is not None:
            self._read_sdi(u)

        cb.beginPass(rt, QColor(Qt.black), QRhiDepthStencilClearValue(1.0, 0), u)
        cb.setViewport(QRhiViewport(0, 0, size.width(), size.height()))
        if has:
            cb.setGraphicsPipeline(self.video_ps)
            for srb in srbs:
                cb.setShaderResources(srb)
                cb.setVertexInput(0, [(self.vbuf, 0)])
                cb.draw(4)
        cb.setGraphicsPipeline(self.overlay_ps)
        for srb, x, y, image in overlays:      # 画像の範囲だけに描く (QRhi のビューポートは左下が原点)
            cb.setViewport(QRhiViewport(x, size.height() - y - image.height(), image.width(), image.height()))
            cb.setShaderResources(srb)
            cb.setVertexInput(0, [(self.vbuf, 0)])
            cb.draw(4)
        cb.endPass()

        self._collect_sdi()
        if has:
            if v.sdi is not None and self.sdi_shaders is not None:
                self._send_sdi(cb, matrix, offset, pic.fmt)
            # 描く命令を出し終えてから、次のコマを裏の組へ送る。次の書き換えの直後 (コマを選んですぐ
            # 描く所) は描くだけになる
            self._preload(cb)
            v.count_painted()
        if self.sdi_pending or self.sdi_drawn is not None:
            v._poll_sdi_later(2)

    # ---------- SDI 出力 ----------
    def _send_sdi(self, cb, matrix, offset, fmt):
        """拡大中の絵を SDI の解像度で描き、2vuy / v210 に詰める。読み出しは次の書き換えで頼む (_read_sdi)。

        画面と同じテクスチャ (いま表の組) を使うので、画面に出したコマと同じコマが出る。
        いつ描くかは player_sdi の説明のとおり (順番に並べるときは新しいコマごと、それ以外は機器のコマごと)。
        描くのと同じ書き換えの間に読み出しまで行うと、4K では GPU の仕事が書き換え 1 回分を超えて画面の
        書き換えを取りこぼし、SDI へ送るコマも減るので分ける。受け取るのはさらにその後 (_collect_sdi)。
        """
        v = self.view
        out = v.sdi
        key = v.sdi_state()
        if key == v._sdi_key:
            return
        sequence = out.sequence
        if sequence:
            # 新しいコマが出るたびに数え、m 枚に 1 枚を描く。拡大の変化だけでは描かない (次のコマに乗る)
            if v.serial == v._sdi_seq_serial:
                return
            v._sdi_seq_serial = v.serial
            v._sdi_seq_count += 1
            if v._sdi_seq_count % sequence[1]:
                return
        elif not out.due():
            if not v._sdi_retry:          # 止まっているときも最後の変化を出すため、後で描き直す
                v._sdi_retry = True
                QTimer.singleShot(max(1, math.ceil(out.wait_time() * 1000)), v._sdi_again)
            return
        TW, H = out.texels, out.height
        target = next((t for t in self._sdi_targets_for(TW, H) if t.state == "free"), None)
        if target is None:                # 送るのが追いつかず、描く先が空いていない。空いたら描き直す
            v._poll_sdi_later(SDI_COLLECT_MS)
            return
        rhi = self.rhi()
        pic = v.picture
        so, ox, oy = view_transform(v.width(), v.height(), v.s, v.tx, v.ty, pic.w, pic.h, out.width, H)
        xform = (ox, oy, pic.w * so, pic.h * so)
        scale, semi = texture_scale(fmt), 1.0 if fmt in SEMI else 0.0
        nearest = v.pixelated
        u = rhi.nextResourceUpdateBatch()
        ds = QRhiDepthStencilClearValue(1.0, 0)
        if out.ten_bit and not self.sdi_codes_ok:
            # 浮動小数点のテクスチャに描けない: 1 回で、コード値を求めながら v210 に詰める
            self._set_uniforms(u, self.sdi_ubufs[1],
                               sdi_uniforms(matrix, offset, scale, semi, 2.0, out.width, H, 1, xform, direct=True))
            srb = self._srb(self.front, ("sdi2", nearest, "direct"), self.sdi_ubufs[1], self.dummy)
            cb.beginPass(target.rt, QColor(0, 0, 0, 0), ds, u)
            cb.setGraphicsPipeline(self._sdi_pipeline("rgba8", target.rpd))
            cb.setViewport(QRhiViewport(0, 0, TW, H))
            cb.setShaderResources(srb)
        elif out.ten_bit:
            # 1 回目: 2 画素ごとに色を変換してコード値を書く。2 回目: それを v210 に詰める
            ctex, crt, crpd, CW, _ = self._sdi_codes_for(TW * 3 // 4, H)
            self._set_uniforms(u, self.sdi_ubufs[0], sdi_uniforms(matrix, offset, scale, semi, 1.0, out.width, H, CW, xform))
            self._set_uniforms(u, self.sdi_ubufs[1], sdi_uniforms(matrix, offset, scale, semi, 2.0, out.width, H, CW, xform))
            srb1 = self._srb(self.front, ("sdi1", nearest), self.sdi_ubufs[0], self.dummy)
            srb2 = self._srb(self.front, ("sdi2", nearest), self.sdi_ubufs[1], ctex)
            cb.beginPass(crt, QColor(0, 0, 0, 0), ds, u)
            cb.setGraphicsPipeline(self._sdi_pipeline("codes", crpd))
            cb.setViewport(QRhiViewport(0, 0, CW, H))
            cb.setShaderResources(srb1)
            cb.setVertexInput(0, [(self.vbuf, 0)])
            cb.draw(4)
            cb.endPass()
            cb.beginPass(target.rt, QColor(0, 0, 0, 0), ds)
            cb.setGraphicsPipeline(self._sdi_pipeline("rgba8", target.rpd))
            cb.setViewport(QRhiViewport(0, 0, TW, H))
            cb.setShaderResources(srb2)
        else:
            self._set_uniforms(u, self.sdi_ubufs[0], sdi_uniforms(matrix, offset, scale, semi, 0.0, out.width, H, 1, xform))
            srb = self._srb(self.front, ("sdi1", nearest), self.sdi_ubufs[0], self.dummy)
            cb.beginPass(target.rt, QColor(0, 0, 0, 0), ds, u)
            cb.setGraphicsPipeline(self._sdi_pipeline("rgba8", target.rpd))
            cb.setViewport(QRhiViewport(0, 0, TW, H))
            cb.setShaderResources(srb)
        cb.setVertexInput(0, [(self.vbuf, 0)])
        cb.draw(4)
        cb.endPass()
        out.rendered()
        v._sdi_key = key
        target.out = out
        target.tag, target.repeat = (SEQUENCE, sequence[0]) if sequence else (out.rendered_frame, 1)
        target.state = "drawn"
        self.sdi_drawn = target
        # 書き換えが来ないとき (停止中) は、少し後に読み出しを頼む
        v._poll_sdi_later(SDI_COLLECT_MS)

    def _sdi_pipeline(self, kind, rpd):
        """SDI 用のパイプライン。描く先の形式 (RGBA8 / v210 のコード値用の RGBA16F) ごとに 1 つ作る。"""
        ps = self.sdi_ps.get(kind)
        if ps is None:
            srb = self._video_srb_for([self.dummy] * 3, True, self.sdi_ubufs[0], self.dummy)
            self._layout_srbs.append(srb)
            ps = self._pipeline("sdi", srb, rpd, vert=self.sdi_shaders[0], frag=self.sdi_shaders[1])
            self.sdi_ps[kind] = ps
        return ps

    def _sdi_targets_for(self, width, height):
        """SDI 用に描く先 (width × height の RGBA8)。大きさが変わったら作り直す。

        送るスレッドへ渡したものは読み出したデータ (SdiTarget.data) の写しを使っているので、
        テクスチャはすぐ捨ててよい。読み出し中のものは Qt が GPU の仕事を終えてから片付ける。
        """
        if self.sdi_targets and (self.sdi_targets[0].width, self.sdi_targets[0].height) != (width, height):
            for t in self.sdi_targets:
                self._abandon(t)
                t.release()
            self.sdi_pending = []
            self.sdi_drawn = None
            self.sdi_targets = []
        if not self.sdi_targets:
            self.sdi_targets = [SdiTarget(self.rhi(), width, height) for _ in range(SDI_TARGETS)]
        return self.sdi_targets

    def _sdi_codes_for(self, width, height):
        """v210 の 1 回目 (2 画素ごとのコード値) を書く先。コード値をそのまま持てる浮動小数点のテクスチャ。"""
        c = self.sdi_codes
        if c is not None and c[3:5] == (width, height):
            return c
        if c is not None:
            for tset in self.sets:           # 古いテクスチャを読む作り置きの srb も捨てる
                for key in [k for k in tset.srbs if k[0] == "sdi2"]:
                    tset.srbs.pop(key).destroy()
            c[1].destroy()
            c[2].destroy()
            c[0].destroy()
        rhi = self.rhi()
        tex = rhi.newTexture(QRhiTexture.RGBA16F, QSize(width, height), 1, QRhiTexture.RenderTarget)
        tex.create()
        rt = rhi.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(tex)))
        rpd = rt.newCompatibleRenderPassDescriptor()
        rt.setRenderPassDescriptor(rpd)
        rt.create()
        self.sdi_codes = (tex, rt, rpd, width, height)
        return self.sdi_codes

    def _abandon(self, t):
        """t の読み出しをもう使わない。まだ届いていなければ、受け皿を _orphans に移して持っておく。"""
        if t.result is not None and t.result.data.isEmpty():
            self._orphans.append((t.result, self._renders))
        t.result = None

    def _read_sdi(self, u):
        """前に描いた SDI の絵の読み出しを頼む (u に積む。待たない)。"""
        target, self.sdi_drawn = self.sdi_drawn, None
        if target.out is not self.view.sdi:
            target.state = "free"
            return
        target.result = QRhiReadbackResult()
        u.readBackTexture(QRhiReadbackDescription(target.tex), target.result)
        target.state = "reading"
        self.sdi_pending.append(target)

    def _collect_sdi(self):
        """読み出しが終わったものを古い順に受け取り、SDI 出力へ渡す。送り終えたものは空きに戻す。

        読み出しは GPU がその書き換えの仕事を終えると届く (1〜2 回後の書き換え)。届いていないものは
        待たずに残す。止めた出力のものは捨てる。
        """
        while self.sdi_done:
            t = self.sdi_done.pop()
            t.data = None
            t.state = "free"         # 大きさが変わって使わなくなったもの (sdi_targets に無い) はこれで捨てられる
        current = self.view.sdi
        while self.sdi_pending:
            t = self.sdi_pending[0]
            if t.out is current and t.result.data.isEmpty():
                break                # 順番を守るため、これより新しいものも待つ
            self.sdi_pending.pop(0)
            if t.out is not current:
                self._abandon(t)
                t.state = "free"
                continue
            self._submit_sdi(t)

    def _submit_sdi(self, t):
        data = QByteArray(t.result.data)     # 読み出しの結果は result と一緒に消えるので、持っておく
        t.result = None
        out = t.out
        arr = np.frombuffer(data, np.uint8)
        if out.accepts_pointer:
            # 送るスレッドへ渡し、そこから機器のコマへ直接写す。データは送り終えるまで持っておく
            t.data = (data, arr)
            t.state = "sending"
            out.submit_pointer(int(arr.ctypes.data), t.tag, lambda: self.sdi_done.append(t), t.repeat)
        else:                       # 写しを渡す (確認用の出力など)
            out.submit(arr.copy(), t.tag, t.repeat)
            t.state = "free"


class VideoItem(QQuickRhiItem):
    """GpuWindow いっぱいの、映像を描く部分。"""

    def __init__(self, view):
        super().__init__(view.contentItem())
        self.view = view

    def createRenderer(self):
        self.renderer = VideoRenderer(self.view)
        return self.renderer


class GpuWindow(ViewBase, QQuickWindow):
    """GPU で表示する (Qt Quick + QRhi。macOS は Metal、Windows は Direct3D)。

    YUV のプレーンをテクスチャにして、色変換と拡大縮小をシェーダーで行う (CPU は画素に触らない)。
    メインウィンドウには createWindowContainer で埋め込む。ウィジェット (QQuickWidget) にしないのは、
    描いた絵を Qt がメインウィンドウ全体に合成し直す手間がかかるため。
    キー入力とファイルのドロップはこのウィンドウに届くので、key_handler / drop_handler へ渡す。
    """

    renderer = "GPU描画"
    pixel_format = "yuv"        # デコード結果の YUV をそのまま受け取る (player_core.gpu_format)
    key_handler = None
    drop_handler = None
    on_failure = None     # GPU 描画が使えないと分かったときに呼ぶ (理由の文字列を渡す)
    initialized = False
    failed = None
    sdi_program = None    # SDI 出力を描けるなら True (描き始めたときに分かる)

    def __init__(self):
        super().__init__()
        self._init_view()
        self.setColor(QColor(Qt.black))
        self.matrix, self.full_range = "bt709", False
        self._color_key = self._color = None   # 色変換の係数の作り置き (color_matrix)
        self.wb = None              # 自動WB の R・G・B の (倍率, ずれ) (入力の表示で使う。white_balance)
        self.next_picture = None    # 次に表示するコマを返す関数 (再生中だけ。先に送っておく)
        self.preload_hits = 0       # 先に送ってあったコマをそのまま描けた回数 (確認用)
        self.preload_misses = 0
        self.sdi = None             # SDI 出力 (player_sdi.SdiOutput)。あれば拡大中の絵を描いて送る
        self._sdi_key = None        # 最後に送った絵 (コマと拡大の状態)。変わらなければ送り直さない
        self._sdi_poll = False      # 読み出しの終わりを確かめ直す予定があるか
        self._sdi_retry = False     # 描けなかった変化を後で描き直す予定があるか
        self._sdi_seq_serial = None   # 順番に並べるとき: 最後に数えた新しいコマ (serial) と、数えた枚数
        self._sdi_seq_count = 0
        self._images = {}           # 重ねるものの名前 → (中身を表す値, 画像, 描く位置 x, y) (overlay_images)
        self._images_state = self._images_shown = None   # 最後に overlay_images が返したものと、そのときの状態
        self._metrics = QFontMetrics(QFont(), QImage(1, 1, QImage.Format_RGBA8888_Premultiplied))
        self.item = VideoItem(self)
        self.sceneGraphError.connect(lambda error, message: self.fail(message))

    def _on_initialized(self, rhi):
        self.renderer = f"GPU描画 ({RHI_NAMES.get(rhi.backend(), rhi.backendName())})"
        self.sdi_program = True if self.item.renderer.sdi_shaders is not None else None
        self.initialized = True

    def fail(self, reason):
        """GPU 描画を使えない。画面側 (on_failure) に CPU 描画へ切り替えてもらう。"""
        if self.failed:
            return
        self.failed = reason
        if self.on_failure:
            QTimer.singleShot(0, lambda: self.on_failure(reason))

    def set_color(self, matrix, full_range):
        self.matrix, self.full_range = matrix, full_range
        self.update()

    def color_matrix(self, bits):
        """YUV → RGB の係数とオフセット (自動WB 込み)。入れるものが変わったときだけ計算し直す。

        書き換えのたびに描くので、毎回計算しない (自動WB が入っていると連立方程式も解くため)。
        """
        key = (self.matrix, self.full_range, bits, self.wb)
        if key != self._color_key:
            self._color = apply_white_balance(*yuv_matrix(self.matrix, self.full_range, bits), self.wb)
            self._color_key = key
        return self._color

    def update(self):
        # 使えなくなった後 (CPU 描画に切り替えた後) は、遅れて届くタイマーから呼ばれても、消えた部品に触らない
        if not self.failed:
            self.item.update()

    def render_soon(self):
        """すぐ描き直す。update() は Windows では 5 ms ほど待ってから描くため、144Hz では
        書き換え 1 回分 (6.9 ms) に間に合わない。描画の要求を直接イベントとして送る。"""
        if self.failed:
            return
        self.item.update()
        QCoreApplication.postEvent(self, QEvent(QEvent.UpdateRequest))

    def grabFramebuffer(self):
        """いまの画面の絵 (確かめる道具用)。"""
        return self.grabWindow()

    def resizeEvent(self, e):
        self.item.setSize(QSizeF(self.width(), self.height()))
        super().resizeEvent(e)

    # ---------- 文字や枠 ----------
    def overlay_images(self, mini, size, has):
        """画像に重ねるものを [(名前, 透明な画像, 描く位置 x, y)] で返す (位置と大きさは描く先 size の画素)。
        動画が無ければ (has が False) 案内の画面。

        毎コマ QPainter で文字を描くと重いので、範囲ごとの小さな画像にし、中身が変わったものだけ描き直す。
        同じ画像のままならテクスチャへも送り直さない (VideoRenderer._overlay)。画面全体を 1 枚にすると、
        ミニマップを出して動かすたびに 25MB ほどを描いて送ることになる。
        """
        # 再生中はほとんどの書き換えで何も変わらないので、範囲や文字の大きさを求める前に確かめる
        state = (has, size.width(), size.height(), self.width(), self.height(), self.placeholder)
        if has:
            state += (self.stats_text, self.stats_warn, round(self.zoom_level(), 2),
                      None if self.sel is None else self.sel.getRect(),
                      None if mini is None else (round(self.s, 6), round(self.tx, 1), round(self.ty, 1)),
                      None if mini is None else mini.getRect())
        if state == self._images_state:
            return self._images_shown
        if has:
            parts = self.overlay_parts(mini, self._metrics)
        else:
            parts = [("placeholder", self.area(), self.placeholder, self.draw_placeholder)]
        full_w, full_h = max(1, size.width()), max(1, size.height())
        # 大きさは描く先の画素数に合わせる。自分で幅 × 拡大率を丸めると、Windows の 125% / 150% などでは
        # Qt の丸めと 1 画素違うことがあり、文字や枠が 1 画素ずれてにじむ
        dpr = full_w / max(1, self.width())
        images = []
        for name, rect, value, paint in parts:
            # 範囲を画素の境目まで広げ (にじみの分も 1 画素足す)、画面からはみ出す分は切る
            x0, y0 = max(0, math.floor(rect.left() * dpr) - 1), max(0, math.floor(rect.top() * dpr) - 1)
            x1, y1 = min(full_w, math.ceil(rect.right() * dpr) + 1), min(full_h, math.ceil(rect.bottom() * dpr) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            key = (x0, y0, x1, y1, dpr, rect.getRect(), value)
            cached = self._images.get(name)
            if cached is None or cached[0] != key:
                image = QImage(x1 - x0, y1 - y0, QImage.Format_RGBA8888_Premultiplied)
                image.setDevicePixelRatio(dpr)
                image.fill(Qt.transparent)
                painter = QPainter(image)
                painter.translate(-x0 / dpr, -y0 / dpr)
                paint(painter)
                painter.end()
                cached = self._images[name] = (key, image, x0, y0)
            images.append((name, *cached[1:]))
        shown = {name for name, *_ in images}
        self._images = {name: v for name, v in self._images.items() if name in shown}
        self._images_state, self._images_shown = state, images
        return images

    # ---------- SDI 出力 ----------
    def sdi_state(self):
        """SDI へ送る絵を決めるもの。変わったときだけ描き直して送る。"""
        return (self.serial, round(self.s, 9), round(self.tx, 3), round(self.ty, 3), self.width(), self.height(),
                self.pixelated, self.matrix, self.full_range, self.wb, id(self.sdi))

    def _poll_sdi_later(self, ms):
        if not self._sdi_poll:
            self._sdi_poll = True
            QTimer.singleShot(ms, self._collect_sdi_later)

    def _collect_sdi_later(self):
        """書き換えが来ないとき (停止中) にも、読み出しを頼み・受け取り・送り終えたものを空きに戻せるよう
        描き直す (それらは描くときに行う)。"""
        self._sdi_poll = False
        r = getattr(self.item, "renderer", None)
        if r is not None and (r.sdi_drawn is not None or r.sdi_pending or r.sdi_done
                              or (self.sdi is not None and self.sdi_state() != self._sdi_key)):
            self.update()

    def _sdi_again(self):
        self._sdi_retry = False
        if self.sdi is not None and self.sdi_state() != self._sdi_key:
            self.update()

    def set_sdi(self, output):
        """SDI 出力を付け替える (None で止める)。古い出力は呼んだ側が閉じる。"""
        self.sdi = output
        self._sdi_key = None              # 古い出力の読み出しは、受け取るときに捨てる
        self.update()
        # 止めた出力が送り終えたものを空きに戻す (呼んだ側が古い出力を閉じた後)
        QTimer.singleShot(50, self._collect_sdi_later)

    # ---------- 入力 ----------
    def keyPressEvent(self, e):
        if self.key_handler:
            self.key_handler(e)

    def event(self, e):
        kind = e.type()
        if kind in (QEvent.DragEnter, QEvent.DragMove) and e.mimeData().hasUrls():
            e.acceptProposedAction()
            return True
        if kind == QEvent.Drop and self.drop_handler:
            self.drop_handler(e)
            return True
        if self.pinch(e):
            return True
        return super().event(e)
