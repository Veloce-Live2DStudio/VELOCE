use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

use veloce_live2d::CubismModel;
use veloce_renderer::Renderer;

#[derive(Default)]
struct VeloceApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    model_path: Option<PathBuf>,
}

fn load_model_textures(renderer: &mut Renderer, path: &Path) -> Result<()> {
    info!("Inspecting model: {}", path.display());

    let report = veloce_model::inspect_model(path)?;

    info!("Model detected: {}", report.model_name);
    info!("Referenced resources: {}", report.resources.len());
    info!("Referenced textures: {}", report.textures.len());

    let moc_path = report
        .resources
        .iter()
        .find(|resource| {
            resource
                .full_path
                .extension()
                .is_some_and(|extension| extension == "moc3")
        })
        .map(|resource| resource.full_path.as_path())
        .context("Model JSON does not reference a MOC3 file")?;

    info!("Loading Cubism model: {}", moc_path.display());

    let cubism_model = CubismModel::load(moc_path)?;

    info!("Cubism Core version: {:#X}", cubism_model.core_version());

    info!("MOC version: {}", cubism_model.moc_version());

    info!(
        "Cubism model statistics: {} parameters | {} parts | {} drawables",
        cubism_model.parameter_count()?,
        cubism_model.part_count()?,
        cubism_model.drawable_count()?
    );

    let drawables = cubism_model.drawables()?;

    info!(
        "Successfully extracted {} drawable geometries and metadata",
        drawables.len()
    );

    for drawable in drawables.iter().take(5) {
        info!(
            "Drawable {}: {} | texture={} | vertices={} | indices={} | opacity={:.2}",
            drawable.index,
            drawable.metadata.id,
            drawable.metadata.texture_index,
            drawable.geometry.positions.len(),
            drawable.geometry.indices.len(),
            drawable.metadata.opacity
        );
    }

    let missing = report.missing_resources();

    if !missing.is_empty() {
        for resource in &missing {
            error!(
                "Missing {}: {}",
                resource.kind,
                resource.full_path.display()
            );
        }

        bail!("Model has missing resources");
    }

    if report.textures.is_empty() {
        bail!("Model does not reference any textures");
    }

    info!("Decoding model textures...");

    let decoded_textures = report
        .textures
        .iter()
        .map(|texture| {
            let decoded = texture.decode_rgba8()?;

            info!(
                "Decoded texture {}: {}x{}",
                decoded.index, decoded.width, decoded.height
            );

            Ok(decoded)
        })
        .collect::<Result<Vec<_>>>()?;

    info!("Uploading textures to GPU...");

    renderer.upload_textures(&decoded_textures)?;

    info!("Uploading Cubism drawables to GPU...");

    renderer.upload_drawables(&drawables)?;

    info!(
        "Model drawable loading successful"
    );

    info!(
        "Model texture loading successful: {} GPU textures",
        renderer.textures.len()
    );

    Ok(())
}

impl ApplicationHandler for VeloceApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attributes = Window::default_attributes()
            .with_title("VELOCE - Live 2D Studio")
            .with_inner_size(LogicalSize::new(1280.0, 800.0))
            .with_min_inner_size(LogicalSize::new(800.0, 600.0));

        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(err) => {
                error!("Could not create window: {err}");
                event_loop.exit();
                return;
            }
        };

        let mut renderer = match Renderer::new(window.clone()) {
            Ok(renderer) => renderer,
            Err(err) => {
                error!("Renderer initialization failed: {err:#}");
                event_loop.exit();
                return;
            }
        };

        if let Some(model_path) = &self.model_path {
            if let Err(err) = load_model_textures(&mut renderer, model_path) {
                error!("Model loading failed: {err:#}");
                event_loop.exit();
                return;
            }
        } else {
            info!("No model specified. Start with a model3.json path.");
        }

        info!("VELOCE desktop initialized");

        self.renderer = Some(renderer);
        self.window = Some(window.clone());

        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = &self.window else {
            return;
        };

        if window.id() != window_id {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                info!("Closing VELOCE");
                event_loop.exit();
            }

            WindowEvent::Resized(size) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }

                window.request_redraw();
            }

            WindowEvent::RedrawRequested => {
                if let Some(renderer) = &mut self.renderer {
                    if let Err(err) = renderer.render() {
                        error!("Rendering failed: {err:#}");
                        event_loop.exit();
                    }
                }
            }

            _ => {}
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    info!("Starting VELOCE - Live 2D Studio");

    veloce_core::initialize();

    let model_path = std::env::args_os().nth(1).map(PathBuf::from);

    let event_loop = EventLoop::new()?;

    let mut app = VeloceApp {
        model_path,
        ..Default::default()
    };

    event_loop.run_app(&mut app)?;

    Ok(())
}

