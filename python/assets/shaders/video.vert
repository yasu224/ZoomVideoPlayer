#version 440
// 画像 (Y/U/V のテクスチャ) を画面の四角に描く。頂点は 0〜1 の四角で、rect で画面上の位置にする
layout(location = 0) in vec2 pos;
layout(location = 0) out vec2 v_uv;
layout(std140, binding = 0) uniform buf {
    mat4 corr;          // QRhi の clipSpaceCorrMatrix (API ごとの座標の違いを直す)
    mat4 yuv_to_rgb;    // YUV → RGB の 3x3 (列ごと = Y, U, V の寄与) を mat4 の左上に入れたもの
    vec4 offset;        // xyz: YUV から引く値
    vec4 params;        // x: scale (16bit テクスチャの値を bits ビットの 0〜1 に直す倍率), y: semi (1: 色差を交互に並べた形式)
    vec4 rect;          // 描く先の四角 (正規化デバイス座標の x0, y0, x1, y1。y は上が +)
} ubuf;
void main() {
    v_uv = pos;
    vec2 p = vec2(mix(ubuf.rect.x, ubuf.rect.z, pos.x), mix(ubuf.rect.y, ubuf.rect.w, pos.y));
    gl_Position = ubuf.corr * vec4(p, 0.0, 1.0);
}
