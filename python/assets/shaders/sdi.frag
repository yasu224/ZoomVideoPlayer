#version 440
// SDI 出力用: 出力の 1 行を RGBA8 のテクセルに見立てて、2vuy (8bit) か v210 (10bit) の並びを
// そのまま書く。読み出した RGBA のバイト列が、そのまま機器へ送る 1 行になる。
// 行は gl_FragCoord.y の小さい方 (読み出したデータの先頭) を画像の上にする。読み出しのデータは
// どの API でもテクスチャのメモリの順 (gl_FragCoord.y の小さい行が先) なので、API によらずこれで合う。
// RGB は切り詰めずに BT.709 の YUV へ戻すので、BT.709 の動画は YUV のまま (超白なども) 出る。
// 2vuy は 1 回で描く (stage 0)。v210 は 2 回に分ける: 2 画素ごとに色を変換して 10bit のコード値を
// 浮動小数点のテクスチャへそのまま書き (stage 1)、それを読んで 6 画素 = 4 語に詰める (stage 2)。
// 浮動小数点のテクスチャに描けない環境 (OpenGL 2.1 など) では、stage 2 でコード値もその場で求める
// (params.w = 1。同じ変換を 4 回ずつ行うので、4K では GPU の仕事が重くなる)。
layout(location = 0) out vec4 fragColor;
layout(std140, binding = 0) uniform buf {
    mat4 yuv_to_rgb;
    vec4 offset;
    vec4 params;        // x: scale, y: semi, z: stage, w: 1 なら stage 2 でコード値もその場で求める
    vec4 sizes;         // xy: 出力の幅・高さ (画素), zw: stage 1 の結果の幅・高さ (テクセル)
    vec4 xform;         // 出力の画素 → 画像の uv: uv = (p - xform.xy) / xform.zw
} ubuf;
layout(binding = 1) uniform sampler2D tex_y;
layout(binding = 2) uniform sampler2D tex_u;
layout(binding = 3) uniform sampler2D tex_v;
layout(binding = 4) uniform sampler2D tex_codes;   // stage 2 で読む、stage 1 の結果 (Y0, Y1, Cb, Cr のコード値)

vec3 yuv_at(float x, float y) {          // 出力の画素 (x 列目, 上から y 行目) の BT.709 の Y, Cb, Cr
    vec2 uv = (vec2(x + 0.5, y + 0.5) - ubuf.xform.xy) / ubuf.xform.zw;
    if (x >= ubuf.sizes.x || uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0)
        return vec3(0.0);
    vec3 src = (ubuf.params.y > 0.5 ? vec3(texture(tex_y, uv).r, texture(tex_u, uv).rg)
                                    : vec3(texture(tex_y, uv).r, texture(tex_u, uv).r, texture(tex_v, uv).r))
               * ubuf.params.x - ubuf.offset.xyz;
    vec3 c = mat3(ubuf.yuv_to_rgb) * src;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return vec3(l, (c.b - l) / 1.8556, (c.r - l) / 1.5748);
}

float code_y(float l, float unit) { return clamp(floor(16.0 * unit + 219.0 * unit * l + 0.5), unit == 4.0 ? 4.0 : 1.0, unit == 4.0 ? 1019.0 : 254.0); }
float code_c(float c, float unit) { return clamp(floor(128.0 * unit + 224.0 * unit * c + 0.5), unit == 4.0 ? 4.0 : 1.0, unit == 4.0 ? 1019.0 : 254.0); }

vec4 word(float c0, float c1, float c2) {   // 10bit を 3 つ詰めた 32bit (下位から) を 4 バイトに
    float b0 = mod(c0, 256.0);
    float b1 = floor(c0 / 256.0) + mod(c1, 64.0) * 4.0;
    float b2 = floor(c1 / 64.0) + mod(c2, 16.0) * 16.0;
    float b3 = floor(c2 / 16.0);
    return vec4(b0, b1, b2, b3) / 255.0;
}

vec4 pair_codes(float x, float y) {       // x 番目の 2 画素 (2x, 2x+1) の Y0, Y1 と、2 画素の平均の Cb, Cr の 10bit のコード値
    vec3 p0 = yuv_at(2.0 * x, y), p1 = yuv_at(2.0 * x + 1.0, y);
    vec2 c = (p0.yz + p1.yz) * 0.5;
    return vec4(code_y(p0.x, 4.0), code_y(p1.x, 4.0), code_c(c.x, 4.0), code_c(c.y, 4.0));
}

vec4 pair_at(float x, float y) {          // stage 1 の結果 (無ければその場で求める): x 番目の 2 画素のコード値
    if (ubuf.params.w > 0.5)
        return pair_codes(x, y);
    return floor(texture(tex_codes, vec2((x + 0.5) / ubuf.sizes.z, (y + 0.5) / ubuf.sizes.w)) + 0.5);
}

void main() {
    float i = floor(gl_FragCoord.x);
    float y = floor(gl_FragCoord.y);
    float stage = ubuf.params.z;
    if (stage > 0.5 && stage < 1.5) {    // 2 画素ごとのコード値
        fragColor = pair_codes(i, y);
        return;
    }
    if (stage < 0.5) {                   // 2vuy: Cb Y0 Cr Y1 (2 画素)
        vec3 p0 = yuv_at(2.0 * i, y), p1 = yuv_at(2.0 * i + 1.0, y);
        vec2 c = (p0.yz + p1.yz) * 0.5;
        fragColor = vec4(code_c(c.x, 1.0), code_y(p0.x, 1.0), code_c(c.y, 1.0), code_y(p1.x, 1.0)) / 255.0;
        return;
    }
    // v210 (stage 2): 6 画素 (3 組) を 4 語 (16 バイト) に詰める。色の変換と丸めは stage 1 で 2 画素ごとに
    // 1 回だけ済ませてあるので、ここは 3 組を読んで詰めるだけ
    float g = floor(i / 4.0);
    float w = i - g * 4.0;
    vec4 q0 = pair_at(g * 3.0, y), q1 = pair_at(g * 3.0 + 1.0, y), q2 = pair_at(g * 3.0 + 2.0, y);
    float Y0 = q0.x, Y1 = q0.y, Y2 = q1.x, Y3 = q1.y, Y4 = q2.x, Y5 = q2.y;
    float Cb0 = q0.z, Cr0 = q0.w, Cb1 = q1.z, Cr1 = q1.w, Cb2 = q2.z, Cr2 = q2.w;
    if (w < 0.5)      fragColor = word(Cb0, Y0, Cr0);
    else if (w < 1.5) fragColor = word(Y1, Cb1, Y2);
    else if (w < 2.5) fragColor = word(Cr1, Y3, Cb2);
    else              fragColor = word(Y4, Cr2, Y5);
}
