#version 440
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
layout(binding = 1) uniform sampler2D tex;     // 乗算済みアルファの RGBA
void main() {
    fragColor = texture(tex, v_uv);
}
