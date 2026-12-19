struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) mask_uv: vec2<f32>,
};

struct DrawableUniforms {
    params: vec4<f32>,
    offset: vec4<f32>,
    multiply_color: vec4<f32>,
    screen_color: vec4<f32>,
};

@group(0) @binding(0)
var model_texture: texture_2d<f32>;

@group(0) @binding(1)
var model_sampler: sampler;

@group(0) @binding(2)
var<uniform> uniforms: DrawableUniforms;

@group(0) @binding(3)
var clip_mask: texture_2d<f32>;

@group(0) @binding(4)
var clip_sampler: sampler;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;

    let position = input.position * uniforms.params.zw + uniforms.offset.xy;
    output.clip_position = vec4<f32>(position, 0.0, 1.0);
    output.mask_uv = vec2<f32>(
        position.x * 0.5 + 0.5,
        0.5 - position.y * 0.5
    );

    // Cubism UVs use a bottom-left texture origin, while uploaded image rows
    // in wgpu start at the top-left. Match Cubism's Direct3D shader convention.
    output.uv = vec2<f32>(input.uv.x, 1.0 - input.uv.y);

    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(model_texture, model_sampler, input.uv);
    var rgb = sampled.rgb * uniforms.multiply_color.rgb;

    rgb += uniforms.screen_color.rgb * (vec3<f32>(1.0) - rgb);

    var alpha = sampled.a * uniforms.params.x;

    if uniforms.params.y > 0.5 {
        alpha *= textureSample(clip_mask, clip_sampler, input.mask_uv).r;
    }

    return vec4<f32>(rgb, alpha);
}

@fragment
fn fs_mask(input: VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(model_texture, model_sampler, input.uv);
    let previous_mask = textureSample(clip_mask, clip_sampler, input.mask_uv).r;
    let mask_alpha = previous_mask * sampled.a * uniforms.params.x;

    return vec4<f32>(mask_alpha, 0.0, 0.0, 1.0);
}
