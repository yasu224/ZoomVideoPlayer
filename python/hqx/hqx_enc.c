// Grass Valley (Canopus) HQX のエンコーダの速い版（hqx_enc.py の encode_planes と同じ計算）。
// BoatViewer の hqx_enc.c (2026-12-16) を元に、入口を YUV を直接受け取る hqx_encode_yuv にしたもの (RGB の入口は外した)。
// build_hqx_mac.sh / build_hqx.bat でビルドして (hqx/libzvp_hqx.dylib / hqx\zvp_hqx.dll)、hqx_enc.py が ctypes で呼ぶ。
// 無ければ hqx_enc.py の numpy 版が動く。
// 符号表・マクロブロックの順は Python 側で作ったものを受け取る（ここには表を持たない）。形式の説明は hqx_enc.py を参照。
// スレッドは使わない（呼ぶ側が何枚かを並べて呼ぶ。ctypes は呼び出しの間 GIL を離す）。
#include <math.h>
#include <stdint.h>
#include <string.h>

// 外から (ctypes で) 呼ぶ関数の印。Windows の DLL は明示しないと外から見えない
#ifdef _WIN32
#define HQX_API __declspec(dllexport)
#else
#define HQX_API __attribute__((visibility("default")))
#endif

typedef struct {
    uint8_t *p, *end;
    uint64_t acc;  // 下位 n ビットが、まだ書いていないビット
    int n;
    int overflow;
} BitWriter;

static inline void put_bits(BitWriter *b, uint64_t code, int len) {  // len は 32 以下
    b->acc = (b->acc << len) | code;
    b->n += len;
    while (b->n >= 8) {
        if (b->p >= b->end) { b->overflow = 1; b->n = 0; return; }
        *b->p++ = (uint8_t)(b->acc >> (b->n - 8));
        b->n -= 8;
    }
}

static inline void put_code(BitWriter *b, uint64_t code, int len) {  // len は 64 未満
    if (len > 32) {
        put_bits(b, code >> 32, len - 32);
        put_bits(b, code & 0xFFFFFFFFu, 32);
    } else if (len > 0) {
        put_bits(b, code, len);
    }
}

// 8 点の正規直交 DCT（偶数・奇数に分けて計算する。掛け算 22 回。行列をそのまま掛けると 64 回）
#define C1 0.49039264f  // 0.5 × cos(kπ/16)
#define C2 0.46193977f
#define C3 0.41573481f
#define C4 0.35355339f
#define C5 0.27778512f
#define C6 0.19134172f
#define C7 0.09754516f
#define DCT8(x0, x1, x2, x3, x4, x5, x6, x7, o, st) do { \
        const float s07 = x0 + x7, d07 = x0 - x7, s16 = x1 + x6, d16 = x1 - x6; \
        const float s25 = x2 + x5, d25 = x2 - x5, s34 = x3 + x4, d34 = x3 - x4; \
        const float e0 = s07 + s34, e3 = s07 - s34, e1 = s16 + s25, e2 = s16 - s25; \
        (o)[0] = (e0 + e1) * C4; \
        (o)[4 * (st)] = (e0 - e1) * C4; \
        (o)[2 * (st)] = e3 * C2 + e2 * C6; \
        (o)[6 * (st)] = e3 * C6 - e2 * C2; \
        (o)[1 * (st)] = d07 * C1 + d16 * C3 + d25 * C5 + d34 * C7; \
        (o)[3 * (st)] = d07 * C3 - d16 * C7 - d25 * C1 - d34 * C5; \
        (o)[5 * (st)] = d07 * C5 - d16 * C1 + d25 * C7 + d34 * C3; \
        (o)[7 * (st)] = d07 * C7 - d16 * C5 + d25 * C3 - d34 * C1; \
    } while (0)

static void fdct8x8(const float *src, int stride, float *out) {
    // out = D · (X - 2048) · Dᵀ（正規直交 DCT。out[行 × 8 + 列]）
    float t[64];
    for (int i = 0; i < 8; i++) {  // 横
        const float *x = src + i * stride;
        DCT8(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], t + i * 8, 1);
    }
    for (int i = 0; i < 8; i++) t[i * 8] -= 2048.0f * 8.0f * C4;  // 2048 を引くのは、横の DC（= 和 × C4）から引くのと同じ
    for (int j = 0; j < 8; j++)  // 縦
        DCT8(t[j], t[8 + j], t[16 + j], t[24 + j], t[32 + j], t[40 + j], t[48 + j], t[56 + j], out + j, 8);
}

// 符号化の表など (Python 側で作って渡す)。mb_x / mb_y: 符号の順に並べたマクロブロックの位置、slice_first: スライスごとの
// 先頭のマクロブロックの番号 17 個。scale_luma / scale_chroma: ジグザグ順 k 番目の係数に掛ける 2 ÷ 量子化の表（64 個）、
// zigzag: 64 個。qs: 量子化の組の q 4 つ、lim: その q での値の上限、tab: その q の符号表の番号
typedef struct {
    const int32_t *mb_x, *mb_y, *slice_first;
    const float *scale_luma, *scale_chroma;
    const int32_t *zigzag, *qs, *lim, *tab;
    const uint32_t *dc_code;
    const uint8_t *dc_len;
    const uint64_t *ac_code;
    const uint8_t *ac_len;
    const uint32_t *eob_code;
    const uint8_t *eob_len;
} Tables;

// マクロブロック 1 つ (Y 16×16、Cb・Cr 8×16。12 bit の値) を符号にして書く
static void encode_mb(BitWriter *bw, const float *Y, const float *Cb, const float *Cr, int quality, const Tables *T) {
    int last_dc = 0;
    for (int b = 0; b < 8; b++) {
        float f[64], z[64];
        const float *scale;
        if (b < 4) {
            fdct8x8(Y + (b >> 1) * 8 * 16 + (b & 1) * 8, 16, f);
            scale = T->scale_luma;
        } else {
            fdct8x8((b < 6 ? Cr : Cb) + (b & 1) * 8 * 8, 8, f);
            scale = T->scale_chroma;
        }
        float amax = 0;
        for (int k = 0; k < 64; k++) z[k] = f[T->zigzag[k]] * scale[k];
        for (int k = 1; k < 64; k++) { float a = fabsf(z[k]); if (a > amax) amax = a; }
        // DC: 11 bit。輝度 4 つ・Cr 2 つ・Cb 2 つの中で、前のブロックとの差
        int dc = (int)rintf(z[0] * 0.5f);
        dc = dc < -1024 ? -1024 : dc > 1023 ? 1023 : dc;
        if (b == 0 || b == 4 || b == 6) last_dc = 0;
        const int sym = (dc - last_dc) & 2047;
        last_dc = dc;
        // AC: 4 つの q のうち、値が符号表の上限に収まるいちばん小さいもの
        int qi = 3;
        for (int i = 0; i < 4; i++)
            if (rint((double)amax / T->qs[i]) <= T->lim[i]) { qi = i; break; }
        const float q = (float)T->qs[qi];
        const int lm = T->lim[qi], t = T->tab[qi];
        if (b == 0) put_bits(bw, (uint64_t)quality, 4);
        put_bits(bw, ((uint64_t)T->dc_code[sym] << 2) | (uint64_t)qi, T->dc_len[sym] + 2);
        const uint64_t *code = T->ac_code + (size_t)t * 63 * 511;
        const uint8_t *len = T->ac_len + (size_t)t * 63 * 511;
        int run = 0, last = 0;
        for (int k = 1; k < 64; k++) {
            int lev = (int)rintf(z[k] / q);
            if (!lev) { run++; continue; }
            lev = lev < -lm ? -lm : lev > lm ? lm : lev;
            const size_t i = (size_t)run * 511 + (size_t)(lev + 255);
            put_code(bw, code[i], len[i]);
            run = 0;
            last = k;
        }
        if (last < 63) put_bits(bw, T->eob_code[t], T->eob_len[t]);
    }
}

// スライスの終わり: バイトの境目へそろえる。大きさ 0 のスライスは読めないので 1 バイトにする
static void end_slice(BitWriter *bw, const uint8_t *out, long start) {
    if (bw->n) put_bits(bw, 0, 8 - bw->n);
    if (bw->p - out == start) put_bits(bw, 0, 8);
}

// ヘッダ (59 バイト) を書いて、全体の大きさを返す。大きすぎる・書き切れなかったときは -1
static long finish(uint8_t *out, const long *offs, const BitWriter *bw, int w, int h) {
    if (bw->overflow || offs[16] >= (1L << 24)) return -1;
    out[0] = 'H'; out[1] = 'Q'; out[2] = 0x80; out[3] = 3;  // プログレッシブ・4:2:2、DC 11 bit
    out[4] = (uint8_t)(w >> 8); out[5] = (uint8_t)w; out[6] = (uint8_t)(h >> 8); out[7] = (uint8_t)h;
    for (int i = 0; i < 17; i++) {
        out[8 + i * 3] = (uint8_t)(offs[i] >> 16);
        out[9 + i * 3] = (uint8_t)(offs[i] >> 8);
        out[10 + i * 3] = (uint8_t)offs[i];
    }
    return offs[16];
}

#define TABLE_ARGS const int32_t *mb_x, const int32_t *mb_y, const int32_t *slice_first, \
                   const float *scale_luma, const float *scale_chroma, const int32_t *zigzag, \
                   const int32_t *qs, const int32_t *lim, const int32_t *tab, \
                   const uint32_t *dc_code, const uint8_t *dc_len, const uint64_t *ac_code, const uint8_t *ac_len, \
                   const uint32_t *eob_code, const uint8_t *eob_len
#define TABLES {mb_x, mb_y, slice_first, scale_luma, scale_chroma, zigzag, qs, lim, tab, \
                dc_code, dc_len, ac_code, ac_len, eob_code, eob_len}

// Y・Cb・Cr (4:2:2。uint16。値を shift ビット右へずらすと 0〜(1 << bits) - 1 の映像の範囲) をそのまま符号にする
// (Zoom Video Player の書き出し・録画用)。RGB を経ないので、10 bit / 12 bit の動画の値が 8 bit に丸められない。
// bits は 8〜16 (12 bit に合わせて 2^(12 - bits) 倍する)。y_stride / c_stride: 1 行の値の数。c_step: 色差の隣の値との
// 間隔 (3 枚に分かれた形式は 1。SDI 入力の p210le のように Cb・Cr を交互に並べた形式は 2 で、cr = cb + 1。値は 16 bit の
// 上位に詰めてあるので shift = 6)。色差の幅は (w + 1) / 2。絵の外は端の値。
// 戻り値: 書いたバイト数。out が足りない・1 フレームが 16 MB 以上なら -1
HQX_API long hqx_encode_yuv(const uint16_t *y, long y_stride, const uint16_t *cb, const uint16_t *cr, long c_stride,
                            int c_step, int w, int h, int bits, int shift, int quality, TABLE_ARGS,
                            uint8_t *out, long cap) {
    if (cap < 59) return -1;
    const Tables T = TABLES;
    const float k = bits <= 12 ? (float)(1 << (12 - bits)) : 1.0f / (float)(1 << (bits - 12));
    const int hw = (w + 1) / 2;
    BitWriter bw = {out + 59, out + cap, 0, 0, 0};
    long offs[17];
    for (int s = 0; s < 16; s++) {
        offs[s] = bw.p - out;
        for (int m = slice_first[s]; m < slice_first[s + 1]; m++) {
            const int x0 = mb_x[m] * 16, y0 = mb_y[m] * 16, cx0 = mb_x[m] * 8;
            float Y[16 * 16], Cb[16 * 8], Cr[16 * 8];
            for (int r = 0; r < 16; r++) {
                const long row = y0 + r < h ? y0 + r : h - 1;
                const uint16_t *yr = y + row * y_stride, *br = cb + row * c_stride, *rr = cr + row * c_stride;
                for (int i = 0; i < 16; i++) {
                    const int c = x0 + i < w ? x0 + i : w - 1;
                    Y[r * 16 + i] = (yr[c] >> shift) * k;
                }
                for (int i = 0; i < 8; i++) {
                    const int c = cx0 + i < hw ? cx0 + i : hw - 1;
                    Cb[r * 8 + i] = (br[(long)c * c_step] >> shift) * k;
                    Cr[r * 8 + i] = (rr[(long)c * c_step] >> shift) * k;
                }
            }
            encode_mb(&bw, Y, Cb, Cr, quality, &T);
        }
        end_slice(&bw, out, offs[s]);
        if (bw.overflow) return -1;
    }
    offs[16] = bw.p - out;
    return finish(out, offs, &bw, w, h);
}
