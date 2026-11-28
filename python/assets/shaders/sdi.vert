#version 440
// SDI 出力用: 描く先全体を覆う四角 (位置だけ)
layout(location = 0) in vec2 pos;
void main() {
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
