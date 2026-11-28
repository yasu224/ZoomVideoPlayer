#version 440
// 文字や枠を描いた透明な画像を、画面全体に重ねる
layout(location = 0) in vec2 pos;
layout(location = 0) out vec2 v_uv;
layout(std140, binding = 0) uniform buf {
    mat4 corr;
} ubuf;
void main() {
    v_uv = pos;
    gl_Position = ubuf.corr * vec4(pos.x * 2.0 - 1.0, 1.0 - pos.y * 2.0, 0.0, 1.0);
}
