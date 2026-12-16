use std::sync::Arc;

use anyhow::{Context, Result, bail};
use tracing::info;
use wgpu::util::DeviceExt;
use wgpu::SurfaceError;
use winit::window::Window;

use veloce_live2d::Drawable;

pub struct GpuTexture {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

struct GpuDrawable {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    index_count: u32,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    pipeline: wgpu::RenderPipeline,
    texture_bind_group_layout: wgpu::BindGroupLayout,

    pub textures: Vec<GpuTexture>,
    drawables: Vec<GpuDrawable>,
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
            adapter_info.name,
            adapter_info.backend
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

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("VELOCE Texture Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float {
                                filterable: true,
                            },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(
                            wgpu::SamplerBindingType::Filtering,
                        ),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("VELOCE Live2D Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/live2d.wgsl").into(),
            ),
        });

        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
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
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        info!("VELOCE render pipeline initialized");

        Ok(Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            texture_bind_group_layout,
            textures: Vec::new(),
            drawables: Vec::new(),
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

            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("VELOCE Live2D Texture"),
                size: wgpu::Extent3d {
                    width: decoded.width,
                    height: decoded.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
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

            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

            let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("VELOCE Live2D Texture Sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            });

            info!(
                "GPU texture uploaded: index={} | {}x{}",
                decoded.index,
                decoded.width,
                decoded.height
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

        // Cubism vertices are expressed in model space. Fit the full model to
        // clip space while preserving its aspect ratio; a fixed multiplier
        // clips models whose canvas uses a different scale.
        let mut bounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for drawable in drawables {
            for position in &drawable.geometry.positions {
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
        let fit_scale = 1.8 / extent;

        for drawable in drawables {
            let geometry = &drawable.geometry;
            let metadata = &drawable.metadata;

            if geometry.positions.len() != geometry.uvs.len() {
                bail!("Drawable {} has mismatched positions and UVs", metadata.id);
            }

            if geometry.positions.is_empty() || geometry.indices.is_empty() {
                continue;
            }

            if geometry.positions.len() > u16::MAX as usize {
                bail!("Drawable {} exceeds u16 vertex index limits", metadata.id);
            }

            if geometry.indices.iter().any(|&index| {
                index as usize >= geometry.positions.len()
            }) {
                bail!("Drawable {} contains an invalid index", metadata.id);
            }

            // csmIsVisible is bit 0 of the dynamic flags. Do not confuse the
            // other change-notification bits with visibility.
            if metadata.dynamic_flags & 0x01 == 0 || metadata.opacity <= 0.0 {
                continue;
            }

            let texture_index = usize::try_from(metadata.texture_index)
                .context("Invalid drawable texture index")?;

            let gpu_texture = self
                .textures
                .iter()
                .find(|texture| texture.index == texture_index)
                .with_context(|| {
                    format!(
                        "Drawable {} references missing texture {}",
                        metadata.id,
                        texture_index
                    )
                })?;

            let mut vertex_data = Vec::with_capacity(
                geometry.positions.len() * 4 * std::mem::size_of::<f32>(),
            );

            for (position, uv) in geometry.positions.iter().zip(&geometry.uvs) {
                let fitted = [
                    (position[0] - center_x) * fit_scale,
                    (position[1] - center_y) * fit_scale,
                ];
                for value in [fitted[0], fitted[1], uv[0], uv[1]] {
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

            let vertex_buffer = self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("VELOCE Drawable Vertex Buffer"),
                    contents: &vertex_data,
                    usage: wgpu::BufferUsages::VERTEX,
                },
            );

            let index_buffer = self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("VELOCE Drawable Index Buffer"),
                    contents: &index_data,
                    usage: wgpu::BufferUsages::INDEX,
                },
            );

            let opacity = metadata.opacity.clamp(0.0, 1.0);
            let uniform_buffer = self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("VELOCE Drawable Uniform"),
                    contents: &opacity.to_le_bytes(),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            );

            let bind_group = self.device.create_bind_group(
                &wgpu::BindGroupDescriptor {
                    label: Some("VELOCE Drawable Bind Group"),
                    layout: &self.texture_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &gpu_texture.view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(
                                &gpu_texture.sampler,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: uniform_buffer.as_entire_binding(),
                        },
                    ],
                },
            );

            gpu_drawables.push(GpuDrawable {
                vertex_buffer,
                index_buffer,
                bind_group,
                index_count: geometry.indices.len() as u32,
            });
        }

        info!(
            "GPU drawable upload complete: {} of {} drawables prepared",
            gpu_drawables.len(),
            drawables.len()
        );

        self.drawables = gpu_drawables;

        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.config.width = width;
        self.config.height = height;

        self.surface.configure(&self.device, &self.config);
    }

    pub fn render(&mut self) -> Result<()> {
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

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("VELOCE Render Encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("VELOCE Live2D Render Pass"),

                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.067,
                            g: 0.090,
                            b: 0.129,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],

                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            render_pass.set_pipeline(&self.pipeline);

            for drawable in &self.drawables {
                render_pass.set_bind_group(0, &drawable.bind_group, &[]);
                render_pass.set_vertex_buffer(
                    0,
                    drawable.vertex_buffer.slice(..),
                );
                render_pass.set_index_buffer(
                    drawable.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint16,
                );

                render_pass.draw_indexed(
                    0..drawable.index_count,
                    0,
                    0..1,
                );
            }
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();

        Ok(())
    }
}
