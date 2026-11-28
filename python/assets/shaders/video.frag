#version 440
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;
layout(std140, binding = 0) uniform buf {
    mat4 corr;
    mat4 yuv_to_rgb;
    vec4 offset;
    vec4 params;
    vec4 rect;
} ubuf;
layout(binding = 1) uniform sampler2D tex_y;
layout(binding = 2) uniform sampler2D tex_u;   // 色差を交互に並べた形式では Cb を r、Cr を g に持つ
layout(binding = 3) uniform sampler2D tex_v;
void main() {
    vec3 yuv = (ubuf.params.y > 0.5 ? vec3(texture(tex_y, v_uv).r, texture(tex_u, v_uv).rg)
                                    : vec3(texture(tex_y, v_uv).r, texture(tex_u, v_uv).r, texture(tex_v, v_uv).r))
               * ubuf.params.x - ubuf.offset.xyz;
    fragColor = vec4(clamp(mat3(ubuf.yuv_to_rgb) * yuv, 0.0, 1.0), 1.0);
}
