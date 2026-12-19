use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use egui::TexturesDelta;
use egui_wgpu::{Renderer as EguiRenderer, ScreenDescriptor};
use tracing::info;
use wgpu::SurfaceError;
use wgpu::util::DeviceExt;
use winit::window::Window;

use veloce_live2d::{Drawable, DrawableFrame};

const MODEL_FIT_FRACTION: f32 = 0.8;
const CLIP_MASK_SIZE: u32 = 2048;
const MIN_MODEL_ZOOM: f32 = 0.5;
const MAX_MODEL_ZOOM: f32 = 5.0;

pub struct GpuTexture {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

struct GpuDrawable {
    index: usize,
    render_rank: usize,
    vertex_offset: u64,
    index_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    bind_groups: [wgpu::BindGroup; 2],
    vertex_count: usize,
    index_count: u32,
    mask_indices: Vec<usize>,
    visible: bool,
    opacity: f32,
    multiply_color: [f32; 4],
    screen_color: [f32; 4],
}

trait DrawableUpdateData {
    fn index(&self) -> usize;
    fn index_count(&self) -> usize;
    fn positions(&self) -> &[[f32; 2]];
    fn dynamic_flags(&self) -> u8;
    fn opacity(&self) -> f32;
    fn multiply_color(&self) -> [f32; 4];
    fn screen_color(&self) -> [f32; 4];
}

impl DrawableUpdateData for Drawable {
    fn index(&self) -> usize {
        self.index
    }

    fn index_count(&self) -> usize {
        self.geometry.indices.len()
    }

    fn positions(&self) -> &[[f32; 2]] {
        &self.geometry.positions
    }

    fn dynamic_flags(&self) -> u8 {
        self.metadata.dynamic_flags
    }

    fn opacity(&self) -> f32 {
        self.metadata.opacity
    }

    fn multiply_color(&self) -> [f32; 4] {
        self.metadata.multiply_color
    }

    fn screen_color(&self) -> [f32; 4] {
        self.metadata.screen_color
    }
}

impl DrawableUpdateData for DrawableFrame {
    fn index(&self) -> usize {
        self.index
    }

    fn index_count(&self) -> usize {
        self.index_count
    }

    fn positions(&self) -> &[[f32; 2]] {
        &self.positions
    }

    fn dynamic_flags(&self) -> u8 {
        self.dynamic_flags
    }

    fn opacity(&self) -> f32 {
        self.opacity
    }

    fn multiply_color(&self) -> [f32; 4] {
        self.multiply_color
    }

    fn screen_color(&self) -> [f32; 4] {
        self.screen_color
    }
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    pipeline: wgpu::RenderPipeline,
    mask_pipeline: wgpu::RenderPipeline,
    egui_renderer: EguiRenderer,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    mipmap_bind_group_layout: wgpu::BindGroupLayout,
    mipmap_pipeline: wgpu::RenderPipeline,
    mipmap_sampler: wgpu::Sampler,
    vertex_buffer: wgpu::Buffer,
    vertex_data: Vec<u8>,

    msaa_sample_count: u32,
    _msaa_texture: Option<wgpu::Texture>,
    msaa_view: Option<wgpu::TextureView>,

    _clip_mask_textures: [wgpu::Texture; 2],
    clip_mask_views: [wgpu::TextureView; 2],
    clip_mask_sampler: wgpu::Sampler,

    pub textures: Vec<GpuTexture>,
    drawables: Vec<GpuDrawable>,
    drawable_lookup: Vec<Option<usize>>,
    model_bounds: Option<[f32; 4]>,
    zoom: f32,
    pan_pixels: [f32; 2],
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Result<Self> {
        pollster::block_on(Self::initialize(window))
    }

    async fn initialize(window: Arc<Window>) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());

        let surface = instance
            .create_surface(window.clone())
            .context("Could not create GPU surface")?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .context("No compatible GPU adapter found")?;

        let adapter_info = adapter.get_info();

        info!(
            "GPU selected: {} | Backend: {:?}",
            adapter_info.name, adapter_info.backend
        );

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("VELOCE GPU Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .context("Could not create GPU device")?;

        let capabilities = surface.get_capabilities(&adapter);

        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| format.is_srgb())
            .or_else(|| capabilities.formats.first().copied())
            .context("No supported surface format found")?;

        let format_features = adapter.get_texture_format_features(format);
        let msaa_sample_count = choose_msaa_sample_count(format_features.flags);

        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .context("No supported surface alpha mode found")?;

        let size = window.inner_size();

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&device, &config);
        let (msaa_texture, msaa_view) = create_msaa_target(
            &device,
            format,
            config.width,
            config.height,
            msaa_sample_count,
        );

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("VELOCE Texture Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("VELOCE Live2D Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/live2d.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VELOCE Live2D Pipeline Layout"),
            bind_group_layouts: &[&texture_bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("VELOCE Live2D Pipeline"),
            layout: Some(&pipeline_layout),

            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                }],
            },

            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),

            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },

            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: msaa_sample_count,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        });

        let mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("VELOCE Clipping Mask Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mask"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let egui_renderer = EguiRenderer::new(&device, format, None, msaa_sample_count, false);
        let (mipmap_bind_group_layout, mipmap_pipeline, mipmap_sampler) =
            create_mipmap_pipeline(&device);
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VELOCE Drawable Vertex Buffer"),
            size: 16,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let create_clip_mask = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: CLIP_MASK_SIZE,
                    height: CLIP_MASK_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let clip_mask_textures = [
            create_clip_mask("VELOCE Clipping Mask A"),
            create_clip_mask("VELOCE Clipping Mask B"),
        ];
        let clip_mask_views = [
            clip_mask_textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            clip_mask_textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        let clip_mask_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("VELOCE Clipping Mask Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        info!("VELOCE render pipeline initialized");
        info!("Surface antialiasing: MSAA x{msaa_sample_count}");

        Ok(Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            mask_pipeline,
            egui_renderer,
            texture_bind_group_layout,
            mipmap_bind_group_layout,
            mipmap_pipeline,
            mipmap_sampler,
            vertex_buffer,
            vertex_data: Vec::new(),
            msaa_sample_count,
            _msaa_texture: msaa_texture,
            msaa_view,
            _clip_mask_textures: clip_mask_textures,
            clip_mask_views,
            clip_mask_sampler,
            textures: Vec::new(),
            drawables: Vec::new(),
            drawable_lookup: Vec::new(),
            model_bounds: None,
            zoom: 1.0,
            pan_pixels: [0.0, 0.0],
        })
    }

    pub fn upload_textures(
        &mut self,
        decoded_textures: &[veloce_model::DecodedTexture],
    ) -> Result<()> {
        let mut gpu_textures = Vec::with_capacity(decoded_textures.len());

        for decoded in decoded_textures {
            if decoded.width == 0 || decoded.height == 0 {
                bail!("Texture {} has invalid dimensions", decoded.index);
            }

            let expected_size = (decoded.width as usize)
                .checked_mul(decoded.height as usize)
                .and_then(|pixels| pixels.checked_mul(4))
                .context("Texture size overflow")?;

            if decoded.rgba8.len() != expected_size {
                bail!("Texture {} has an invalid RGBA buffer", decoded.index);
            }

            let bytes_per_row = decoded
                .width
                .checked_mul(4)
                .context("Texture row size overflow")?;
            let mip_level_count = u32::BITS - decoded.width.max(decoded.height).leading_zeros();

            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("VELOCE Live2D Texture"),
                size: wgpu::Extent3d {
                    width: decoded.width,
                    height: decoded.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });

            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &decoded.rgba8,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(decoded.height),
                },
                wgpu::Extent3d {
                    width: decoded.width,
                    height: decoded.height,
                    depth_or_array_layers: 1,
                },
            );

            if mip_level_count > 1 {
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("VELOCE Texture Mipmap Encoder"),
                        });

                for mip_level in 1..mip_level_count {
                    let source_view = texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("VELOCE Mipmap Source"),
                        format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        aspect: wgpu::TextureAspect::All,
                        base_mip_level: mip_level - 1,
                        mip_level_count: Some(1),
                        base_array_layer: 0,
                        array_layer_count: Some(1),
                        usage: None,
                    });
                    let target_view = texture.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("VELOCE Mipmap Target"),
                        format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        aspect: wgpu::TextureAspect::All,
                        base_mip_level: mip_level,
                        mip_level_count: Some(1),
                        base_array_layer: 0,
                        array_layer_count: Some(1),
                        usage: None,
                    });
                    let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("VELOCE Mipmap Bind Group"),
                        layout: &self.mipmap_bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&source_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.mipmap_sampler),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("VELOCE Generate Texture Mipmap"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&self.mipmap_pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.draw(0..3, 0..1);
                }

                self.queue.submit(Some(encoder.finish()));
            }

            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

            let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("VELOCE Live2D Texture Sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                lod_max_clamp: (mip_level_count - 1) as f32,
                ..Default::default()
            });

            info!(
                "GPU texture uploaded: index={} | {}x{}",
                decoded.index, decoded.width, decoded.height
            );

            gpu_textures.push(GpuTexture {
                index: decoded.index,
                width: decoded.width,
                height: decoded.height,
                texture,
                view,
                sampler,
            });
        }

        self.textures = gpu_textures;

        info!(
            "GPU texture upload complete: {} textures",
            self.textures.len()
        );

        Ok(())
    }

    pub fn upload_drawables(&mut self, drawables: &[Drawable]) -> Result<()> {
        let mut gpu_drawables = Vec::with_capacity(drawables.len());
        let mut all_vertex_data = Vec::new();
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut mask_sources = HashSet::new();

        for drawable in drawables {
            if drawable.index >= drawables.len() {
                bail!("Drawable index {} is out of range", drawable.index);
            }

            for &mask_index in &drawable.metadata.masks {
                let mask_index =
                    usize::try_from(mask_index).context("Invalid drawable mask index")?;

                if mask_index >= drawables.len() {
                    bail!(
                        "Drawable {} references out-of-range mask {}",
                        drawable.metadata.id,
                        mask_index
                    );
                }

                mask_sources.insert(mask_index);
            }

            for position in &drawable.geometry.positions {
                if !position[0].is_finite() || !position[1].is_finite() {
                    bail!(
                        "Drawable {} contains non-finite vertex data",
                        drawable.metadata.id
                    );
                }

                bounds[0] = bounds[0].min(position[0]);
                bounds[1] = bounds[1].min(position[1]);
                bounds[2] = bounds[2].max(position[0]);
                bounds[3] = bounds[3].max(position[1]);
            }
        }

        if !bounds.iter().all(|value| value.is_finite()) {
            bail!("Cubism model has no finite drawable bounds");
        }

        let center_x = (bounds[0] + bounds[2]) * 0.5;
        let center_y = (bounds[1] + bounds[3]) * 0.5;
        let extent = (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);

        if extent <= f32::EPSILON {
            bail!("Cubism model has degenerate drawable bounds");
        }

        let scales = projection_scales(bounds, self.config.width, self.config.height, self.zoom);
        let mut drawable_lookup = vec![None; drawables.len()];

        for (render_rank, drawable) in drawables.iter().enumerate() {
            let geometry = &drawable.geometry;
            let metadata = &drawable.metadata;
            let is_mask_source = mask_sources.contains(&drawable.index);

            if geometry.positions.len() != geometry.uvs.len() {
                bail!("Drawable {} has mismatched positions and UVs", metadata.id);
            }

            if geometry.positions.is_empty() || geometry.indices.is_empty() {
                if is_mask_source {
                    bail!(
                        "Drawable {} is used as a mask but has no geometry",
                        metadata.id
                    );
                }
                info!(
                    "Skipping drawable {} ({}): no renderable geometry",
                    drawable.index, metadata.id
                );
                continue;
            }

            if geometry.positions.len() > u16::MAX as usize {
                bail!("Drawable {} exceeds u16 vertex index limits", metadata.id);
            }

            if geometry
                .indices
                .iter()
                .any(|&index| index as usize >= geometry.positions.len())
            {
                bail!("Drawable {} contains an invalid index", metadata.id);
            }

            let visible = metadata.dynamic_flags & 0x01 != 0 && metadata.opacity > 0.0;

            let texture_index = usize::try_from(metadata.texture_index)
                .context("Invalid drawable texture index")?;

            let gpu_texture = self
                .textures
                .iter()
                .find(|texture| texture.index == texture_index)
                .with_context(|| {
                    format!(
                        "Drawable {} references missing texture {}",
                        metadata.id, texture_index
                    )
                })?;

            let mut vertex_data =
                Vec::with_capacity(geometry.positions.len() * 4 * std::mem::size_of::<f32>());

            for (position, uv) in geometry.positions.iter().zip(&geometry.uvs) {
                let centered = [position[0] - center_x, position[1] - center_y];

                if !uv[0].is_finite() || !uv[1].is_finite() {
                    bail!("Drawable {} contains non-finite UV data", metadata.id);
                }

                for value in [centered[0], centered[1], uv[0], uv[1]] {
                    if !value.is_finite() {
                        bail!("Drawable {} contains non-finite vertex data", metadata.id);
                    }

                    vertex_data.extend_from_slice(&value.to_le_bytes());
                }
            }

            let index_data: Vec<u8> = geometry
                .indices
                .iter()
                .flat_map(|index| index.to_le_bytes())
                .collect();

            let vertex_offset = all_vertex_data.len() as u64;
            all_vertex_data.extend_from_slice(&vertex_data);

            let index_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("VELOCE Drawable Index Buffer"),
                    contents: &index_data,
                    usage: wgpu::BufferUsages::INDEX,
                });

            let opacity = metadata.opacity.clamp(0.0, 1.0);
            let mask_indices = metadata
                .masks
                .iter()
                .map(|&index| usize::try_from(index).context("Invalid drawable mask index"))
                .collect::<Result<Vec<_>>>()?;

            let uniform_contents = uniform_bytes(
                opacity,
                !mask_indices.is_empty(),
                scales,
                pan_clip_offset(self.pan_pixels, self.config.width, self.config.height),
                metadata.multiply_color,
                metadata.screen_color,
            );
            let uniform_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("VELOCE Drawable Uniform"),
                        contents: &uniform_contents,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    });

            let bind_groups = std::array::from_fn(|mask_slot| {
                create_drawable_bind_group(
                    &self.device,
                    &self.texture_bind_group_layout,
                    &gpu_texture.view,
                    &gpu_texture.sampler,
                    &uniform_buffer,
                    &self.clip_mask_views[mask_slot],
                    &self.clip_mask_sampler,
                )
            });

            let gpu_index = gpu_drawables.len();
            drawable_lookup[drawable.index] = Some(gpu_index);

            gpu_drawables.push(GpuDrawable {
                index: drawable.index,
                render_rank,
                vertex_offset,
                index_buffer,
                uniform_buffer,
                bind_groups,
                vertex_count: geometry.positions.len(),
                index_count: geometry.indices.len() as u32,
                mask_indices,
                visible,
                opacity,
                multiply_color: metadata.multiply_color,
                screen_color: metadata.screen_color,
            });
        }

        for &mask_index in &mask_sources {
            if drawable_lookup[mask_index].is_none() {
                bail!("Could not prepare drawable {mask_index} for use as a mask");
            }
        }

        if all_vertex_data.is_empty() {
            bail!("Cubism model has no renderable drawable geometry");
        }

        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("VELOCE Drawable Vertex Buffer"),
                contents: &all_vertex_data,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });

        info!(
            "GPU drawable upload complete: {} of {} drawables prepared",
            gpu_drawables.len(),
            drawables.len()
        );

        self.vertex_buffer = vertex_buffer;
        self.vertex_data = all_vertex_data;
        self.drawables = gpu_drawables;
        self.drawable_lookup = drawable_lookup;
        self.model_bounds = Some(bounds);
        self.pan_pixels = [0.0, 0.0];
        self.update_drawable_uniforms();

        Ok(())
    }

    pub fn update_drawables(&mut self, drawables: &[Drawable]) -> Result<()> {
        self.update_drawables_with_offset(drawables, [0.0, 0.0])
    }

    pub fn update_drawables_with_offset(
        &mut self,
        drawables: &[Drawable],
        normalized_offset: [f32; 2],
    ) -> Result<()> {
        self.update_drawable_data(drawables, normalized_offset)
    }

    pub fn update_drawable_frames_with_offset(
        &mut self,
        drawables: &[DrawableFrame],
        normalized_offset: [f32; 2],
    ) -> Result<()> {
        self.update_drawable_data(drawables, normalized_offset)
    }

    fn update_drawable_data<T: DrawableUpdateData>(
        &mut self,
        drawables: &[T],
        normalized_offset: [f32; 2],
    ) -> Result<()> {
        if drawables.len() != self.drawable_lookup.len() {
            bail!(
                "Drawable count changed from {} to {} during model update",
                self.drawable_lookup.len(),
                drawables.len()
            );
        }

        let bounds = self
            .model_bounds
            .context("Cannot update drawables before initial upload")?;
        let center_x = (bounds[0] + bounds[2]) * 0.5;
        let center_y = (bounds[1] + bounds[3]) * 0.5;
        let scales = projection_scales(bounds, self.config.width, self.config.height, self.zoom);
        if normalized_offset.iter().any(|value| !value.is_finite()) {
            bail!("Model translation contains non-finite values");
        }
        let offset_x = normalized_offset[0].clamp(-1.0, 1.0) * (bounds[2] - bounds[0]) * 0.08;
        let offset_y = normalized_offset[1].clamp(-1.0, 1.0) * (bounds[3] - bounds[1]) * 0.05;

        for (render_rank, drawable) in drawables.iter().enumerate() {
            let gpu_slot = self
                .drawable_lookup
                .get(drawable.index())
                .and_then(|slot| *slot);
            let Some(gpu_slot) = gpu_slot else {
                if drawable.positions().is_empty() || drawable.index_count() == 0 {
                    continue;
                }

                bail!(
                    "Drawable {} was not prepared for live updates",
                    drawable.index()
                );
            };

            let gpu_drawable = &self.drawables[gpu_slot];
            if drawable.index() != gpu_drawable.index
                || drawable.positions().len() != gpu_drawable.vertex_count
                || drawable.index_count() as u32 != gpu_drawable.index_count
            {
                bail!(
                    "Drawable {} changed its GPU geometry layout",
                    drawable.index()
                );
            }
            let vertex_offset = usize::try_from(gpu_drawable.vertex_offset)
                .context("Drawable vertex offset exceeds addressable memory")?;

            for (vertex_index, position) in drawable.positions().iter().enumerate() {
                for (component, value) in [
                    position[0] - center_x + offset_x,
                    position[1] - center_y + offset_y,
                ]
                .into_iter()
                .enumerate()
                {
                    if !value.is_finite() {
                        bail!(
                            "Drawable {} contains non-finite data during update",
                            drawable.index()
                        );
                    }

                    let byte_offset = vertex_offset + vertex_index * 16 + component * 4;
                    self.vertex_data[byte_offset..byte_offset + 4]
                        .copy_from_slice(&value.to_le_bytes());
                }
            }

            let opacity = drawable.opacity().clamp(0.0, 1.0);
            let multiply_color = drawable.multiply_color();
            let screen_color = drawable.screen_color();
            if !opacity.is_finite()
                || multiply_color
                    .iter()
                    .chain(screen_color.iter())
                    .any(|value| !value.is_finite())
            {
                bail!(
                    "Drawable {} contains invalid color or opacity values",
                    drawable.index()
                );
            }

            let gpu_drawable = &mut self.drawables[gpu_slot];
            let uniforms_changed = opacity != gpu_drawable.opacity
                || multiply_color != gpu_drawable.multiply_color
                || screen_color != gpu_drawable.screen_color;
            gpu_drawable.render_rank = render_rank;
            gpu_drawable.visible = drawable.dynamic_flags() & 0x01 != 0 && drawable.opacity() > 0.0;
            if uniforms_changed {
                gpu_drawable.opacity = opacity;
                gpu_drawable.multiply_color = multiply_color;
                gpu_drawable.screen_color = screen_color;

                let uniform_contents = uniform_bytes(
                    gpu_drawable.opacity,
                    !gpu_drawable.mask_indices.is_empty(),
                    scales,
                    pan_clip_offset(self.pan_pixels, self.config.width, self.config.height),
                    gpu_drawable.multiply_color,
                    gpu_drawable.screen_color,
                );
                self.queue
                    .write_buffer(&gpu_drawable.uniform_buffer, 0, &uniform_contents);
            }
        }

        self.queue
            .write_buffer(&self.vertex_buffer, 0, &self.vertex_data);

        self.drawables.sort_by_key(|drawable| drawable.render_rank);
        self.drawable_lookup.fill(None);

        for (gpu_slot, drawable) in self.drawables.iter().enumerate() {
            self.drawable_lookup[drawable.index] = Some(gpu_slot);
        }

        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.config.width = width;
        self.config.height = height;

        let (msaa_texture, msaa_view) = create_msaa_target(
            &self.device,
            self.config.format,
            self.config.width,
            self.config.height,
            self.msaa_sample_count,
        );
        self._msaa_texture = msaa_texture;
        self.msaa_view = msaa_view;

        self.surface.configure(&self.device, &self.config);
        self.update_drawable_uniforms();
    }

    pub fn zoom(&self) -> f32 {
        self.zoom
    }

    pub fn set_zoom(&mut self, zoom: f32) -> Result<()> {
        if !zoom.is_finite() {
            bail!("Model zoom must be finite");
        }

        self.zoom = zoom.clamp(MIN_MODEL_ZOOM, MAX_MODEL_ZOOM);
        self.update_drawable_uniforms();
        Ok(())
    }

    pub fn pan_by_pixels(&mut self, delta: [f32; 2]) -> Result<()> {
        if delta.iter().any(|value| !value.is_finite()) {
            bail!("Model pan delta must be finite");
        }

        let next_pan = [self.pan_pixels[0] + delta[0], self.pan_pixels[1] + delta[1]];
        if next_pan.iter().any(|value| !value.is_finite()) {
            bail!("Model pan exceeds the supported range");
        }

        self.pan_pixels = next_pan;
        self.update_drawable_uniforms();
        Ok(())
    }

    pub fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan_pixels = [0.0, 0.0];
        self.update_drawable_uniforms();
    }

    fn update_drawable_uniforms(&self) {
        let Some(bounds) = self.model_bounds else {
            return;
        };

        let scales = projection_scales(bounds, self.config.width, self.config.height, self.zoom);

        for drawable in &self.drawables {
            let contents = uniform_bytes(
                drawable.opacity,
                !drawable.mask_indices.is_empty(),
                scales,
                pan_clip_offset(self.pan_pixels, self.config.width, self.config.height),
                drawable.multiply_color,
                drawable.screen_color,
            );

            self.queue
                .write_buffer(&drawable.uniform_buffer, 0, &contents);
        }
    }

    pub fn render(&mut self) -> Result<()> {
        self.render_with_egui(&[], &TexturesDelta::default(), 1.0)
    }

    pub fn render_with_egui(
        &mut self,
        paint_jobs: &[egui::ClippedPrimitive],
        textures_delta: &TexturesDelta,
        pixels_per_point: f32,
    ) -> Result<()> {
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,

            Err(SurfaceError::Lost | SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }

            Err(SurfaceError::Timeout) => return Ok(()),

            Err(SurfaceError::OutOfMemory) => {
                bail!("GPU ran out of memory");
            }

            Err(SurfaceError::Other) => {
                bail!("Unknown GPU surface error");
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let render_view = self.msaa_view.as_ref().unwrap_or(&view);
        let resolve_target = self.msaa_view.as_ref().map(|_| &view);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("VELOCE Render Encoder"),
            });

        for (texture_id, image_delta) in &textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *texture_id, image_delta);
        }

        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };
        let user_command_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            paint_jobs,
            &screen_descriptor,
        );

        {
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("VELOCE Clear Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: render_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.96,
                            g: 0.97,
                            b: 0.99,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],

                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        let mut drawable_position = 0;

        while drawable_position < self.drawables.len() {
            let drawable = &self.drawables[drawable_position];

            if !drawable.visible {
                drawable_position += 1;
                continue;
            }

            if drawable.mask_indices.is_empty() {
                let start = drawable_position;

                while drawable_position < self.drawables.len()
                    && self.drawables[drawable_position].mask_indices.is_empty()
                {
                    drawable_position += 1;
                }

                let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("VELOCE Drawable Render Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: render_view,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });

                render_pass.set_pipeline(&self.pipeline);

                for drawable in &self.drawables[start..drawable_position] {
                    if !drawable.visible {
                        continue;
                    }

                    render_pass.set_bind_group(0, &drawable.bind_groups[0], &[]);
                    render_pass
                        .set_vertex_buffer(0, self.vertex_buffer.slice(drawable.vertex_offset..));
                    render_pass.set_index_buffer(
                        drawable.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    render_pass.draw_indexed(0..drawable.index_count, 0, 0..1);
                }

                continue;
            }

            {
                let _clear_mask_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("VELOCE Clear Clipping Mask"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.clip_mask_views[0],
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }

            let mut current_mask_slot = 0;

            for &mask_index in &drawable.mask_indices {
                let source_slot = self
                    .drawable_lookup
                    .get(mask_index)
                    .and_then(|slot| *slot)
                    .with_context(|| {
                        format!(
                            "Drawable {} references unavailable mask {}",
                            drawable.index, mask_index
                        )
                    })?;
                let mask_source = &self.drawables[source_slot];
                let output_mask_slot = 1 - current_mask_slot;

                {
                    let mut mask_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("VELOCE Build Clipping Mask"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.clip_mask_views[output_mask_slot],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });

                    mask_pass.set_pipeline(&self.mask_pipeline);
                    mask_pass.set_bind_group(0, &mask_source.bind_groups[current_mask_slot], &[]);
                    mask_pass.set_vertex_buffer(
                        0,
                        self.vertex_buffer.slice(mask_source.vertex_offset..),
                    );
                    mask_pass.set_index_buffer(
                        mask_source.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint16,
                    );
                    mask_pass.draw_indexed(0..mask_source.index_count, 0, 0..1);
                }

                current_mask_slot = output_mask_slot;
            }

            {
                let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("VELOCE Clipped Drawable Render Pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: render_view,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });

                render_pass.set_pipeline(&self.pipeline);
                render_pass.set_bind_group(0, &drawable.bind_groups[current_mask_slot], &[]);
                render_pass
                    .set_vertex_buffer(0, self.vertex_buffer.slice(drawable.vertex_offset..));
                render_pass
                    .set_index_buffer(drawable.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                render_pass.draw_indexed(0..drawable.index_count, 0, 0..1);
            }

            drawable_position += 1;
        }

        if !paint_jobs.is_empty() {
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("VELOCE Egui Overlay Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: render_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            self.egui_renderer.render(
                &mut render_pass.forget_lifetime(),
                paint_jobs,
                &screen_descriptor,
            );
        }

        let mut command_buffers = user_command_buffers;
        command_buffers.push(encoder.finish());
        self.queue.submit(command_buffers);

        for texture_id in &textures_delta.free {
            self.egui_renderer.free_texture(texture_id);
        }

        frame.present();

        Ok(())
    }
}

fn create_mipmap_pipeline(
    device: &wgpu::Device,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline, wgpu::Sampler) {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("VELOCE Mipmap Bind Group Layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("VELOCE Mipmap Shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mipmap.wgsl").into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("VELOCE Mipmap Pipeline Layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("VELOCE Mipmap Pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("VELOCE Mipmap Generator Sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    (bind_group_layout, pipeline, sampler)
}

fn create_drawable_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    texture_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniform_buffer: &wgpu::Buffer,
    clip_mask_view: &wgpu::TextureView,
    clip_mask_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("VELOCE Drawable Bind Group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(clip_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(clip_mask_sampler),
            },
        ],
    })
}

fn choose_msaa_sample_count(flags: wgpu::TextureFormatFeatureFlags) -> u32 {
    if !flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE) {
        return 1;
    }

    [4, 2]
        .into_iter()
        .find(|&count| flags.sample_count_supported(count))
        .unwrap_or(1)
}

fn create_msaa_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    sample_count: u32,
) -> (Option<wgpu::Texture>, Option<wgpu::TextureView>) {
    if sample_count == 1 {
        return (None, None);
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("VELOCE MSAA Surface"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    (Some(texture), Some(view))
}

fn projection_scales(bounds: [f32; 4], width: u32, height: u32, zoom: f32) -> [f32; 2] {
    let viewport_width = width.max(1) as f32;
    let viewport_height = height.max(1) as f32;
    let model_width = (bounds[2] - bounds[0]).max(f32::EPSILON);
    let model_height = (bounds[3] - bounds[1]).max(f32::EPSILON);
    let pixels_per_model_unit = (viewport_width * MODEL_FIT_FRACTION / model_width)
        .min(viewport_height * MODEL_FIT_FRACTION / model_height)
        * zoom;

    [
        pixels_per_model_unit * 2.0 / viewport_width,
        pixels_per_model_unit * 2.0 / viewport_height,
    ]
}

fn pan_clip_offset(pan_pixels: [f32; 2], width: u32, height: u32) -> [f32; 2] {
    [
        pan_pixels[0] * 2.0 / width.max(1) as f32,
        -pan_pixels[1] * 2.0 / height.max(1) as f32,
    ]
}

fn uniform_bytes(
    opacity: f32,
    clipped: bool,
    scales: [f32; 2],
    offset: [f32; 2],
    multiply_color: [f32; 4],
    screen_color: [f32; 4],
) -> Vec<u8> {
    [
        opacity,
        if clipped { 1.0 } else { 0.0 },
        scales[0],
        scales[1],
        offset[0],
        offset[1],
        0.0,
        0.0,
        multiply_color[0],
        multiply_color[1],
        multiply_color[2],
        multiply_color[3],
        screen_color[0],
        screen_color[1],
        screen_color[2],
        screen_color[3],
    ]
    .into_iter()
    .flat_map(|value| value.to_le_bytes())
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_four_sample_antialiasing_when_supported() {
        let flags = wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4
            | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE;

        assert_eq!(choose_msaa_sample_count(flags), 4);
    }

    #[test]
    fn falls_back_when_multisample_resolve_is_unavailable() {
        let flags = wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4;

        assert_eq!(choose_msaa_sample_count(flags), 1);
    }

    #[test]
    fn mipmap_shader_validates_as_wgsl() {
        let module = naga::front::wgsl::parse_str(include_str!("shaders/mipmap.wgsl"))
            .expect("mipmap shader should parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("mipmap shader should validate");
    }

    #[test]
    fn projection_keeps_model_aspect_ratio_in_wide_viewport() {
        let scales = projection_scales([-1.0, -2.0, 1.0, 2.0], 1280, 800, 1.0);

        assert!((scales[0] * 1280.0 - scales[1] * 800.0).abs() < f32::EPSILON);
        assert!((scales[1] * 2.0 * 800.0 - 640.0).abs() < f32::EPSILON);
    }

    #[test]
    fn projection_keeps_model_aspect_ratio_in_portrait_viewport() {
        let scales = projection_scales([-1.0, -2.0, 1.0, 2.0], 600, 900, 1.0);

        assert!((scales[0] * 600.0 - scales[1] * 900.0).abs() < f32::EPSILON);
        assert!((scales[1] * 2.0 * 900.0 - 720.0).abs() < f32::EPSILON);
    }

    #[test]
    fn zoom_scales_model_projection() {
        let bounds = [-1.0, -2.0, 1.0, 2.0];
        let fit = projection_scales(bounds, 1280, 800, 1.0);
        let zoomed = projection_scales(bounds, 1280, 800, 2.0);

        assert!((zoomed[0] - fit[0] * 2.0).abs() < f32::EPSILON);
        assert!((zoomed[1] - fit[1] * 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn pan_pixels_translate_model_by_the_same_viewport_distance() {
        assert_eq!(pan_clip_offset([40.0, 30.0], 800, 600), [0.1, -0.1]);
        assert_eq!(pan_clip_offset([-40.0, -30.0], 800, 600), [-0.1, 0.1]);
    }
}
