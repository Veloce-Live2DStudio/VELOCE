struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct DrawableUniforms {
    opacity: f32,
};

@group(0) @binding(0)
var model_texture: texture_2d<f32>;

@group(0) @binding(1)
var model_sampler: sampler;

@group(0) @binding(2)
var<uniform> uniforms: DrawableUniforms;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;

    output.clip_position = vec4<f32>(input.position, 0.0, 1.0);

    // Cubism UVs use a bottom-left texture origin, while uploaded image rows
    // in wgpu start at the top-left. Match Cubism's Direct3D shader convention.
    output.uv = vec2<f32>(input.uv.x, 1.0 - input.uv.y);

    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(model_texture, model_sampler, input.uv);

    return vec4<f32>(
        sampled.rgb,
        sampled.a * uniforms.opacity
    );
}
