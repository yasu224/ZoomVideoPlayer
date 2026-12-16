"""Grass Valley (Canopus) HQX のエンコーダ（numpy 版は OS に依らない。C 版 hqx/hqx_enc.c をビルドしてあればそちらを使う）。

BoatViewer の hqx_enc.py (2026-12-16) を、Zoom Video Player の書き出し (player_export) 用にしたもの。変えたのは、C 版の
探し方 (このアプリの hqx/ フォルダ。build_hqx_mac.sh / build_hqx.bat で作る) と、入口を YUV をそのまま受け取る
encode_yuv にしたこと (RGB から作る入口は使わないので外した)。

FFmpeg には HQX のデコーダしか無いので、動画を HQX で書き出すために、デコーダ（FFmpeg 7.1 の libavcodec/hqx.c・
hqxdsp.c・hqxvlc.c）が読める並びのデータを作る。確かめてあるのは「FFmpeg（と同じデコーダを使う OpenCV）で読み戻せて、
元の絵に戻る」ことだけ。EDIUS など Grass Valley の製品で読めるかは確かめていない（ヘッダのうち、デコーダが見ないビットに
何を入れるべきか分からないため 0 にしてある）。

形式（デコーダから読み取ったもの）:
  - 4:2:2・プログレッシブ・12 bit・フレーム内だけの圧縮。1 フレーム = ヘッダ 59 バイト + スライス 16 個
  - ヘッダ: "HQ"、[2] = 0x80（プログレッシブ）| 形式（0 = 4:2:2）、[3] = DC の精度 - 8（ここでは 11 bit = 3）、幅・高さ（16 bit）、
    スライスの始まりの位置 17 個（24 bit。ヘッダの先頭から）。数は上位バイトが先
  - マクロブロックは 16×16 画素で、輝度 4 ブロック（左上・右上・左下・右下）、Cr 2 ブロック（上・下）、Cb 2 ブロックの順。
    スライスごとのマクロブロックの順は、画面全体に散らばるように混ぜてある（_mb_order）
  - マクロブロックの先頭に、量子化の組（4 つの q の組 16 通り。QUANTS）の番号 4 bit
  - ブロック: DC の差分（可変長。輝度 4 つ・Cr 2 つ・Cb 2 つの中で前のブロックとの差）、組の中の q の番号 2 bit、AC の
    （前のゼロの数 run, 値 lev）の可変長符号を、ジグザグ順に 64 個目まで。符号表は q の大きさで 6 通り。
    lev = 0 の符号は「ゼロが run + 1 個」、run = 64 はブロックの終わり
  - 係数 = 正規直交 DCT の係数 × 2 ÷ 量子化の表（輝度・色差）。AC はさらに q で割る。画素は 12 bit で 2048 を引いたもの
"""
from __future__ import annotations

import ctypes
import functools
import os
import struct
import threading
from fractions import Fraction

import numpy as np

import hqx_tables
from player_os import IS_WIN, bundled_file

HEADER_SIZE = 59
SLICES = 16
DC_BITS = 11  # DC の精度（9〜11。11 がいちばん細かい）

# 量子化の組（マクロブロックごとに 1 組。ブロックはその 4 つから選ぶ）
QUANTS = np.array([
    [0x1, 0x2, 0x4, 0x8], [0x1, 0x3, 0x6, 0xC], [0x2, 0x4, 0x8, 0x10], [0x3, 0x6, 0xC, 0x18],
    [0x4, 0x8, 0x10, 0x20], [0x6, 0xC, 0x18, 0x30], [0x8, 0x10, 0x20, 0x40], [0xA, 0x14, 0x28, 0x50],
    [0xC, 0x18, 0x30, 0x60], [0x10, 0x20, 0x40, 0x80], [0x18, 0x30, 0x60, 0xC0], [0x20, 0x40, 0x80, 0x100],
    [0x30, 0x60, 0xC0, 0x180], [0x40, 0x80, 0x100, 0x200], [0x60, 0xC0, 0x180, 0x300], [0x80, 0x100, 0x200, 0x400]])
QUANT_LUMA = np.array([
    16, 16, 16, 19, 19, 19, 42, 44, 16, 16, 19, 19, 19, 38, 43, 45, 16, 19, 19, 19, 40, 41, 45, 48, 19, 19, 19, 40, 41, 42, 46, 49,
    19, 19, 40, 41, 42, 43, 48, 101, 19, 38, 41, 42, 43, 44, 98, 104, 42, 43, 45, 46, 48, 98, 109, 116, 44, 45, 48, 49, 101, 104, 116, 123],
    np.float32)
QUANT_CHROMA = np.array([
    16, 16, 19, 25, 26, 26, 42, 44, 16, 19, 25, 25, 26, 38, 43, 91, 19, 25, 26, 27, 40, 41, 91, 96, 25, 25, 27, 40, 41, 84, 93, 197,
    26, 26, 40, 41, 84, 86, 191, 203, 26, 38, 41, 84, 86, 177, 197, 209, 42, 43, 91, 93, 191, 197, 219, 232, 44, 91, 96, 197, 203, 209, 232, 246],
    np.float32)
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])
_SHUFFLE = (0, 5, 11, 14, 2, 7, 9, 13, 1, 4, 10, 15, 3, 6, 8, 12)
_AC_FROM = (0, 8, 16, 32, 64, 128)       # 符号表が替わる q
_LEV_MAX = (255, 255, 127, 63, 31, 15)   # 符号表ごとの、値 lev の大きさの上限
# 画質（量子化の組の番号 0〜15）。小さいほど細かい。1080p・30 fps の実際の映像で、2 が 150〜200 Mbps（輝度の PSNR 53 dB）、
# 4 が 100〜140 Mbps（48〜50 dB）、6 が 60〜100 Mbps（44〜47 dB）。4K はその約 3 倍
QUALITY_DEFAULT = 4

_n = np.arange(8)
_DCT = (np.sqrt(2 / 8) * np.cos((2 * _n[None, :] + 1) * _n[:, None] * np.pi / 16)).astype(np.float32)
_DCT[0] /= np.sqrt(2)


@functools.lru_cache(maxsize=1)
def _tables():
    """符号化の表 → (DC の符号, DC の長さ, AC の符号 [6][63][511], AC の長さ, ブロックの終わりの符号 [6], その長さ)。
    AC は [符号表, run（0〜62）, lev + 255] で引く。表に無い (run, lev) は「ゼロ run 個」+「(0, lev)」の 2 つをつないだもの"""
    dc, acs = hqx_tables.load()
    code = np.zeros((6, 63, 511), np.uint64)
    length = np.zeros((6, 63, 511), np.int64)
    eob_code, eob_len = np.zeros(6, np.uint64), np.zeros(6, np.int64)
    for k, ((lb, eb, _n_rows), lut) in enumerate(zip(hqx_tables.AC_META, acs)):
        best: dict[tuple[int, int], tuple[int, int]] = {}

        def add(run, lev, c, ln):
            if (run, lev) not in best or ln < best[(run, lev)][1]:
                best[(run, lev)] = (c, ln)

        for v in range(1 << lb):
            lev, run, bits = (int(x) for x in lut[v])
            if bits == -1:  # 2 段目: 添字 = lev + 続く eb ビット。bits は 1 段目からの全体の長さ
                for e in range(1 << eb):
                    l2, r2, b2 = (int(x) for x in lut[lev + e])
                    add(r2, l2, ((v << eb) | e) >> (lb + eb - b2), b2)
            else:
                add(run, lev, v >> (lb - bits), bits)
        eob_code[k], eob_len[k] = best[(64, 0)]
        for run in range(63):
            for lev in range(-_LEV_MAX[k], _LEV_MAX[k] + 1):
                if lev == 0:
                    continue
                c, ln = best.get((run, lev), (0, 0))
                if run and (0, lev) in best:  # ゼロが run 個（符号は run - 1）のあとに (0, lev)
                    zc, zl = best[(run - 1, 0)]
                    lc, ll = best[(0, lev)]
                    if not ln or zl + ll < ln:
                        c, ln = (zc << ll) | lc, zl + ll
                code[k, run, lev + 255], length[k, run, lev + 255] = c, ln
    return dc[:, 0].astype(np.uint64), dc[:, 1].copy(), code, length, eob_code, eob_len


def _mb_order(mb_w: int, mb_h: int) -> list[list[tuple[int, int]]]:
    """スライスごとの、マクロブロック (x, y) の順（hqx.c の decode_slice と同じ計算）"""
    grp_w, grp_h = (mb_w + 4) // 5, (mb_h + 4) // 5
    grp_h_edge, grp_v_edge = grp_w * (mb_w // grp_w), grp_h * (mb_h // grp_h)
    grp_v_rest, grp_h_rest = mb_w - grp_h_edge, mb_h - grp_v_edge
    num_mbs = mb_w * mb_h
    num_tiles = (num_mbs + 479) // 480
    std = num_mbs // (16 * num_tiles)
    out = []
    for s in range(SLICES):
        mbs, g_tile = [], s * num_tiles
        for tile in range(num_tiles):
            blocks, limit = std, -1
            if g_tile < num_mbs - std * 16 * num_tiles:
                limit, blocks = std, std + 1
            for i in range(blocks):
                if i == limit:
                    addr = g_tile + 16 * num_tiles * i
                else:
                    addr = tile + 16 * num_tiles * i + num_tiles * _SHUFFLE[(i + s) & 15]
                loc_row = grp_h * (addr // (grp_h * mb_w))
                loc_addr = addr % (grp_h * mb_w)
                if loc_row >= grp_v_edge:
                    x, pos = grp_w * (loc_addr // (grp_h_rest * grp_w)), loc_addr % (grp_h_rest * grp_w)
                else:
                    x, pos = grp_w * (loc_addr // (grp_h * grp_w)), loc_addr % (grp_h * grp_w)
                if x >= grp_h_edge:
                    mbs.append((x + pos % grp_v_rest, loc_row + pos // grp_v_rest))
                else:
                    mbs.append((x + pos % grp_w, loc_row + pos // grp_w))
            g_tile += 1
        out.append(mbs)
    return out


@functools.lru_cache(maxsize=4)
def _layout(width: int, height: int):
    """大きさごとに 1 回だけ作るもの → (符号化する幅, 高さ, ブロックを符号の順に並べる添字, スライスごとの先頭のブロックの番号 17 個)。
    添字は「輝度のブロック全部、Cr のブロック全部、Cb のブロック全部」を横の順に並べた配列に対するもの"""
    cw, ch = (width + 15) // 16 * 16, (height + 15) // 16 * 16
    mb_w, mb_h = cw // 16, ch // 16
    order = _mb_order(mb_w, mb_h)
    seen = sorted(m for s in order for m in s)
    if seen != sorted((x, y) for y in range(mb_h) for x in range(mb_w)):
        raise ValueError(f"HQX のマクロブロックの並びを作れません（{width}x{height}）")
    yw, n_y, n_c = mb_w * 2, mb_w * 2 * mb_h * 2, mb_w * mb_h * 2
    idx, first = [], [0]
    for mbs in order:
        for x, y in mbs:
            idx += [y * 2 * yw + x * 2, y * 2 * yw + x * 2 + 1, (y * 2 + 1) * yw + x * 2, (y * 2 + 1) * yw + x * 2 + 1,
                    n_y + y * 2 * mb_w + x, n_y + (y * 2 + 1) * mb_w + x,
                    n_y + n_c + y * 2 * mb_w + x, n_y + n_c + (y * 2 + 1) * mb_w + x]
        first.append(len(idx))
    return cw, ch, np.array(idx), np.array(first)


def _blocks(plane: np.ndarray, quant: np.ndarray) -> np.ndarray:
    """面（高さ・幅とも 8 の倍数。12 bit の値）→ 8×8 のブロックごとの係数（ブロック数 × 64。ジグザグ順。q で割る前）"""
    h, w = plane.shape
    x = (plane - 2048.0).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    f = np.matmul(np.matmul(_DCT, x), _DCT.T).reshape(-1, 64)
    f *= (2.0 / quant)
    return f[:, ZIGZAG]


def _pad(plane: np.ndarray, h: int, w: int) -> np.ndarray:
    ph, pw = h - plane.shape[0], w - plane.shape[1]
    return np.pad(plane, ((0, ph), (0, pw)), mode="edge") if ph or pw else plane


def _sum_at(w: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    """vals を、番号 w（小さい順に並んでいる）ごとに足したもの（長さ n）"""
    cnt = np.bincount(w, minlength=n)  # 番号ごとの個数 → 先頭の添字（searchsorted より速い。1080p で 13 → 2 ms）
    idx = np.cumsum(cnt) - cnt
    # reduceat は「次の添字の手前まで」を足す。うしろの空の番号の添字（= len(vals)）がそのまま使えるように、0 を 1 つ足しておく
    # （添字を len(vals) - 1 に丸めると、最後の値が足されない）
    out = np.add.reduceat(np.append(vals, vals.dtype.type(0)), idx)
    out[cnt == 0] = 0
    return out


def encode_planes(y: np.ndarray, cb: np.ndarray, cr: np.ndarray, width: int, height: int,
                  quality: int = QUALITY_DEFAULT) -> bytes:
    """Y・Cb・Cr（12 bit の値の float32。4:2:2 で色差は横が半分）→ HQX の 1 フレーム（numpy 版）"""
    dc_code, dc_len, ac_code, ac_len, eob_code, eob_len = _tables()
    cw, ch, order, first = _layout(width, height)
    z = np.concatenate([_blocks(_pad(y, ch, cw), QUANT_LUMA), _blocks(_pad(cr, ch, cw // 2), QUANT_CHROMA),
                        _blocks(_pad(cb, ch, cw // 2), QUANT_CHROMA)])[order]
    nb = len(z)
    # DC: 11 bit（係数の半分）。輝度 4 つ・Cr 2 つ・Cb 2 つの中で、前のブロックとの差
    dc = np.clip(np.rint(z[:, 0] * 0.5), -1024, 1023).astype(np.int64).reshape(-1, 8)
    diff = dc.copy()
    diff[:, [1, 2, 3, 5, 7]] -= dc[:, [0, 1, 2, 4, 6]]
    sym = (diff & 2047).reshape(-1)
    # AC: 組の 4 つの q のうち、値が符号表の上限に収まるいちばん小さいもの
    qs = QUANTS[quality]
    tab = np.searchsorted(_AC_FROM, qs, side="right") - 1  # 4 つの q それぞれの符号表の番号
    lim = np.array(_LEV_MAX)[tab]
    ac = z[:, 1:]
    amax = np.abs(ac).max(axis=1)
    fits = np.rint(amax[:, None] / qs[None, :]) <= lim[None, :]
    qi = np.where(fits.any(axis=1), fits.argmax(axis=1), 3)
    q = qs[qi]
    table = tab[qi]
    lev = np.rint(ac / q[:, None].astype(np.float32)).astype(np.int16)  # 小さい型の方が、0 でない所を探すのが速い
    np.clip(lev, -lim[qi][:, None], lim[qi][:, None], out=lev)
    rows, cols = np.nonzero(lev)
    nnz = np.bincount(rows, minlength=nb)
    # 1 ブロック = 頭（DC + q の番号。マクロブロックの先頭は量子化の組の番号も）、AC、終わりの符号
    k = len(rows)
    start = np.cumsum(nnz + 2) - (nnz + 2)
    n_ent = k + 2 * nb
    codes = np.zeros(n_ent, np.uint64)
    lens = np.zeros(n_ent, np.int64)
    head = (dc_code[sym] << np.uint64(2)) | qi.astype(np.uint64)
    hlen = dc_len[sym] + 2
    head[0::8] |= np.uint64(quality) << hlen[0::8].astype(np.uint64)
    hlen[0::8] += 4
    codes[start], lens[start] = head, hlen
    if k:
        same = np.zeros(k, bool)
        same[1:] = rows[1:] == rows[:-1]
        prev = np.zeros(k, np.int64)
        prev[1:] = cols[:-1] + 1
        run = cols - np.where(same, prev, 0)
        pos = np.arange(k) + 2 * rows + 1
        t = table[rows]
        v = lev[rows, cols].astype(np.int64) + 255
        codes[pos], lens[pos] = ac_code[t, run, v], ac_len[t, run, v]
    # 終わりの符号: 最後の係数（63 番目）まで入っていれば要らない
    last = np.full(nb, -1)
    has = nnz > 0
    last[has] = cols[(np.cumsum(nnz) - 1)[has]]  # 行ごとに列の小さい順に並んでいるので、行の最後の要素
    need = last < 62
    tail = start + nnz + 1
    codes[tail] = np.where(need, eob_code[table], 0)
    lens[tail] = np.where(need, eob_len[table], 0)
    # スライスごとにバイトの境目へそろえて、全体を 64 bit の語に詰める
    ent_first = np.append(start, n_ent)[first]
    cum = np.cumsum(lens)
    at_slice = np.append(0, cum)[ent_first]
    # デコーダは大きさ 0 のスライスを受け付けないので、マクロブロックが無いスライス（とても小さい絵）も 1 バイトにする
    size = np.maximum((np.diff(at_slice) + 7) // 8 * 8, 8)
    sbit = np.append(0, np.cumsum(size))
    bitpos = cum - lens + np.repeat(sbit[:-1] - at_slice[:-1], np.diff(ent_first))
    keep = lens > 0
    codes, lens, bitpos = codes[keep], lens[keep], bitpos[keep]
    w, e = bitpos >> 6, (bitpos & 63) + lens
    hi = np.where(e <= 64, codes << np.clip(64 - e, 0, 63).astype(np.uint64), codes >> np.clip(e - 64, 0, 63).astype(np.uint64))
    lo = np.where(e > 64, codes << np.clip(128 - e, 0, 63).astype(np.uint64), 0).astype(np.uint64)
    n_words = int(sbit[-1] + 63) // 64 + 1
    words = _sum_at(w, hi, n_words) + _sum_at(w + 1, lo, n_words)
    data = words.astype(">u8").tobytes()[:int(sbit[-1]) // 8]
    offs = HEADER_SIZE + sbit // 8
    if offs[-1] >= 1 << 24:
        raise ValueError("HQX の 1 フレームが大きすぎます（16 MB 以上）")
    head_bytes = b"HQ" + bytes([0x80, DC_BITS - 8]) + struct.pack(">HH", width, height) + b"".join(
        struct.pack(">I", int(o))[1:] for o in offs)
    return head_bytes + data


_native_lock = threading.Lock()


# 速い版のライブラリ (build_hqx_mac.sh / build_hqx.bat で hqx/ に作る)
NATIVE_LIB = "zvp_hqx.dll" if IS_WIN else "libzvp_hqx.dylib"


def _native():
    """速い版（hqx/hqx_enc.c をビルドしたもの）の hqx_encode_yuv の関数。使えなければ None
    （環境変数 ZVP_HQX_NATIVE=0 のときも）。何本かのスレッドから同時に初めて呼ばれても、読み込みは 1 回だけ"""
    with _native_lock:
        return _load_native()


@functools.lru_cache(maxsize=1)
def _load_native():
    if os.environ.get("ZVP_HQX_NATIVE") == "0":
        return None
    try:
        path = bundled_file("hqx", NATIVE_LIB)
        if not path:
            return None
        fn = ctypes.CDLL(path).hqx_encode_yuv
    except (OSError, AttributeError):
        return None
    p, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_long     # C の long (Windows では 32 bit) に合わせる
    fn.argtypes = [p, n, p, p, n, i, i, i, i, i, i, *([p] * 15), p, n]
    fn.restype = n
    return fn


@functools.lru_cache(maxsize=4)
def _native_layout(width: int, height: int):
    """速い版へ渡す、符号の順のマクロブロックの位置 → (x, y, スライスごとの先頭の番号 17 個)"""
    order = _mb_order((width + 15) // 16, (height + 15) // 16)
    _layout(width, height)  # 並びが全部のマクロブロックを 1 回ずつ通ることの確かめ
    mbs = np.array([m for s in order for m in s], np.int32).reshape(-1, 2)
    first = np.cumsum([0] + [len(s) for s in order]).astype(np.int32)
    return np.ascontiguousarray(mbs[:, 0]), np.ascontiguousarray(mbs[:, 1]), first


@functools.lru_cache(maxsize=16)
def _native_tables(quality: int):
    """速い版へ渡す表（_tables のものを C の型にしたもの）と、量子化の組 quality の q・値の上限・符号表の番号"""
    dc_code, dc_len, ac_code, ac_len, eob_code, eob_len = _tables()
    qs = QUANTS[quality].astype(np.int32)
    tab = (np.searchsorted(_AC_FROM, qs, side="right") - 1).astype(np.int32)
    return ((2.0 / QUANT_LUMA[ZIGZAG]).astype(np.float32),
            (2.0 / QUANT_CHROMA[ZIGZAG]).astype(np.float32), ZIGZAG.astype(np.int32), qs, np.array(_LEV_MAX, np.int32)[tab], tab,
            dc_code.astype(np.uint32), dc_len.astype(np.uint8), np.ascontiguousarray(ac_code), ac_len.astype(np.uint8),
            eob_code.astype(np.uint32), eob_len.astype(np.uint8))


def _capacity(w: int, h: int) -> int:
    return HEADER_SIZE + ((w + 15) // 16) * ((h + 15) // 16) * 2600 + 64  # マクロブロック 1 つは最大でも 2.6 kB 未満


def encode_yuv(y: np.ndarray, cb: np.ndarray, cr: np.ndarray, bits: int, quality: int = QUALITY_DEFAULT,
               shift: int = 0) -> bytes:
    """Y・Cb・Cr（4:2:2。uint16 の 2 次元配列。値を shift ビット右へずらすと bits ビットの映像の範囲。色差の幅は
    (幅 + 1) // 2）→ HQX の 1 フレーム。

    RGB を経ずに 12 bit の値にして符号にするので、10 bit の動画の値が 8 bit に丸められない。速い版があればそれで、
    無ければ numpy で作る（encode_planes）。配列は写さずにそのまま読む: 行の途中が詰まっていなくてよく（行の間隔）、
    色差は 1 つおきでもよい（SDI 入力の p210le のように Cb・Cr を交互に並べた形式を uv[:, 0::2] / uv[:, 1::2] で渡す）
    """
    h, w = y.shape
    native = _native()
    if native is not None:
        arrays = (*_native_layout(w, h), *_native_tables(quality))
        cap = _capacity(w, h)
        out = np.empty(cap, np.uint8)
        if y.strides[1] != 2:
            y = np.ascontiguousarray(y)
        if cb.strides != cr.strides or cb.strides[1] % 2 or cb.strides[0] % 2:
            cb, cr = np.ascontiguousarray(cb), np.ascontiguousarray(cr)
        n = native(y.ctypes.data, y.strides[0] // 2, cb.ctypes.data, cr.ctypes.data, cb.strides[0] // 2,
                   cb.strides[1] // 2, w, h, bits, shift, quality, *(a.ctypes.data for a in arrays), out.ctypes.data, cap)
        if n > 0:
            return out[:n].tobytes()
        if n == -1 and cap >= 1 << 24:
            raise ValueError("HQX の 1 フレームが大きすぎます（16 MB 以上）")
    k = np.float32(2.0 ** (12 - bits))
    y, cb, cr = ((a >> shift) if shift else a for a in (y, cb, cr))
    return encode_planes(y.astype(np.float32) * k, cb.astype(np.float32) * k, cr.astype(np.float32) * k, w, h, quality)


# ----------------------------------------------------------------------
# AVI（ffmpeg へパイプで渡すための、いちばん簡単な形。大きさは分からないまま書き、音声・索引は付けない）
def avi_header(width: int, height: int, fps: float) -> bytes:
    """HQX（FourCC "CHQX"）の映像 1 本の AVI の頭（このあとに avi_chunk を続ける）"""
    fr = Fraction(fps).limit_denominator(1001)

    def chunk(tag: bytes, body: bytes) -> bytes:
        return tag + struct.pack("<I", len(body)) + body + (b"\0" if len(body) % 2 else b"")

    def lst(tag: bytes, body: bytes) -> bytes:
        return b"LIST" + struct.pack("<I", len(body) + 4) + tag + body

    avih = struct.pack("<14I", int(round(1e6 / fps)), 0, 0, 0, 0, 0, 1, 0, width, height, 0, 0, 0, 0)
    strh = b"vids" + b"CHQX" + struct.pack("<IHHIIIIIIIIhhhh", 0, 0, 0, 0, fr.denominator, fr.numerator, 0, 0, 0, 0xFFFFFFFF, 0,
                                           0, 0, width, height)
    strf = struct.pack("<IiiHH4sIiiII", 40, width, height, 1, 24, b"CHQX", width * height * 3, 0, 0, 0, 0)
    hdrl = lst(b"hdrl", chunk(b"avih", avih) + lst(b"strl", chunk(b"strh", strh) + chunk(b"strf", strf)))
    return b"RIFF" + struct.pack("<I", 0xFFFFFFF0) + b"AVI " + hdrl + b"LIST" + struct.pack("<I", 0xFFFFFF00) + b"movi"


def avi_chunk(frame: bytes) -> bytes:
    return b"00dc" + struct.pack("<I", len(frame)) + frame + (b"\0" if len(frame) % 2 else b"")
