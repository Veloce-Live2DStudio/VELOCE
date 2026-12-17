use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::{
    Arc,
    mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError},
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use veloce_live2d::{CubismModel, CubismParameter, Drawable, DrawableFrame};
use veloce_renderer::Renderer;

const DRAG_STIFFNESS: f32 = 240.0;
const DRAG_DAMPING: f32 = 32.0;
const ROLL_STIFFNESS: f32 = 150.0;
const ROLL_DAMPING: f32 = 24.0;
const PHYSICS_STIFFNESS_BASE: f32 = 80.0;
const PHYSICS_STIFFNESS_ACCELERATION: f32 = 10.0;
const PHYSICS_DAMPING_BASE: f32 = 14.0;
const PHYSICS_DAMPING_DELAY: f32 = 9.0;
const PHYSICS_DAMPING_MOBILITY: f32 = 5.0;

#[derive(Default)]
struct Spring {
    position: f32,
    velocity: f32,
}

impl Spring {
    fn advance(&mut self, target: f32, delta_time: f32, stiffness: f32, damping: f32) {
        let delta_time = delta_time.clamp(0.0, 0.05);
        let steps = (delta_time / (1.0 / 120.0)).ceil().max(1.0) as usize;
        let step_time = delta_time / steps as f32;
        for _ in 0..steps {
            let acceleration = (target - self.position) * stiffness - self.velocity * damping;
            self.velocity += acceleration * step_time;
            self.position += self.velocity * step_time;
        }

        if (target - self.position).abs() < 0.0005 && self.velocity.abs() < 0.001 {
            self.position = target;
            self.velocity = 0.0;
        }
    }
}

struct PhysicsInput {
    parameter_index: usize,
    weight: f32,
    reflect: bool,
}

struct PhysicsOutput {
    parameter_index: usize,
    inputs: Vec<PhysicsInput>,
    scale: f32,
    weight: f32,
    stiffness: f32,
    damping: f32,
    spring: Spring,
}

#[derive(Default)]
struct SecondaryPhysics {
    outputs: Vec<PhysicsOutput>,
}

impl SecondaryPhysics {
    fn load(report: &veloce_model::ModelReport, parameters: &[CubismParameter]) -> Result<Self> {
        let Some(resource) = report
            .resources
            .iter()
            .find(|resource| resource.kind == "Physics")
        else {
            info!("Model has no physics3.json; using only drag and idle motion");
            return Ok(Self::default());
        };

        let contents = std::fs::read_to_string(&resource.full_path).with_context(|| {
            format!(
                "Could not read physics file {}",
                resource.full_path.display()
            )
        })?;
        let json: Value = serde_json::from_str(&contents)
            .with_context(|| format!("Invalid physics JSON {}", resource.full_path.display()))?;
        Self::from_json(&json, parameters)
    }

    fn from_json(json: &Value, parameters: &[CubismParameter]) -> Result<Self> {
        let settings = json
            .get("PhysicsSettings")
            .and_then(Value::as_array)
            .context("Physics file has no PhysicsSettings array")?;

        let mut physics = Self::default();

        for setting in settings {
            let inputs = setting
                .get("Input")
                .and_then(Value::as_array)
                .context("Physics setting has no Input array")?
                .iter()
                .map(|input| -> Result<Option<PhysicsInput>> {
                    let id = input
                        .get("Source")
                        .and_then(|source| source.get("Id"))
                        .and_then(Value::as_str)
                        .context("Physics input has no source parameter ID")?;
                    let Some(parameter) = parameters.iter().find(|parameter| parameter.id == id)
                    else {
                        info!("Ignoring physics input for missing model parameter {id}");
                        return Ok(None);
                    };
                    Ok(Some(PhysicsInput {
                        parameter_index: parameter.index,
                        weight: input
                            .get("Weight")
                            .and_then(Value::as_f64)
                            .context("Physics input has an invalid Weight")?
                            as f32,
                        reflect: input
                            .get("Reflect")
                            .and_then(Value::as_bool)
                            .context("Physics input has an invalid Reflect")?,
                    }))
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();

            if inputs.is_empty() {
                continue;
            }

            let vertices = setting
                .get("Vertices")
                .and_then(Value::as_array)
                .context("Physics setting has no Vertices array")?;
            let outputs = setting
                .get("Output")
                .and_then(Value::as_array)
                .context("Physics setting has no Output array")?;

            for output in outputs {
                let id = output
                    .get("Destination")
                    .and_then(|destination| destination.get("Id"))
                    .and_then(Value::as_str)
                    .context("Physics output has no destination parameter ID")?;
                let Some(parameter) = parameters.iter().find(|parameter| parameter.id == id) else {
                    info!("Ignoring physics output for missing model parameter {id}");
                    continue;
                };
                let vertex_index = output
                    .get("VertexIndex")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok())
                    .context("Physics output has an invalid VertexIndex")?;
                let vertex = vertices
                    .get(vertex_index)
                    .context("Physics output VertexIndex is out of range")?;
                let delay = physics_number(vertex, "Delay")?;
                let mobility = physics_number(vertex, "Mobility")?;
                let acceleration = physics_number(vertex, "Acceleration")?;

                physics.outputs.push(PhysicsOutput {
                    parameter_index: parameter.index,
                    inputs: inputs
                        .iter()
                        .map(|input| PhysicsInput {
                            parameter_index: input.parameter_index,
                            weight: input.weight,
                            reflect: input.reflect,
                        })
                        .collect(),
                    scale: physics_number(output, "Scale")?,
                    weight: physics_number(output, "Weight")? / 100.0,
                    stiffness: PHYSICS_STIFFNESS_BASE
                        + acceleration.clamp(0.0, 10.0) * PHYSICS_STIFFNESS_ACCELERATION,
                    damping: PHYSICS_DAMPING_BASE
                        + delay.clamp(0.0, 1.0) * PHYSICS_DAMPING_DELAY
                        + (1.0 - mobility.clamp(0.0, 1.0)) * PHYSICS_DAMPING_MOBILITY,
                    spring: Spring::default(),
                });
            }
        }

        info!(
            "Loaded approximate secondary physics for {} model parameters",
            physics.outputs.len()
        );
        Ok(physics)
    }

    fn apply(
        &mut self,
        model: &mut CubismModel,
        parameters: &[CubismParameter],
        delta_time: f32,
    ) -> Result<()> {
        let mut input_values = vec![None; parameters.len()];
        for output in &self.outputs {
            for input in &output.inputs {
                if input_values
                    .get(input.parameter_index)
                    .context("Physics input parameter index is invalid")?
                    .is_none()
                {
                    input_values[input.parameter_index] =
                        Some(model.parameter_value(input.parameter_index)?);
                }
            }
        }

        for output in &mut self.outputs {
            let mut weighted_input = 0.0;
            let mut total_weight = 0.0;

            for input in &output.inputs {
                let parameter = parameters
                    .get(input.parameter_index)
                    .context("Physics input parameter index is invalid")?;
                let range = (parameter.maximum - parameter.minimum) * 0.5;
                if range <= f32::EPSILON {
                    continue;
                }

                let value = input_values[input.parameter_index]
                    .context("Physics input value was not sampled")?;
                let mut value = (value - parameter.default_value) / range;
                if input.reflect {
                    value = -value;
                }
                let weight = input.weight / 100.0;
                weighted_input += value.clamp(-1.0, 1.0) * weight;
                total_weight += weight.abs();
            }

            let target = if total_weight > f32::EPSILON {
                (weighted_input / total_weight) * output.scale
            } else {
                0.0
            };
            output
                .spring
                .advance(target, delta_time, output.stiffness, output.damping);

            let parameter = parameters
                .get(output.parameter_index)
                .context("Physics output parameter index is invalid")?;
            let range = (parameter.maximum - parameter.minimum) * 0.5;
            let value = parameter.default_value + output.spring.position * range * output.weight;
            model.set_parameter_value(
                output.parameter_index,
                value.clamp(parameter.minimum, parameter.maximum),
            )?;
        }

        Ok(())
    }
}

struct ModelInstance {
    model: CubismModel,
    parameters: Vec<CubismParameter>,
    drawables: Vec<Drawable>,
    physics: SecondaryPhysics,
    name: String,
}

struct ActiveModel {
    name: String,
    worker: Option<ModelWorker>,
}

struct LoadingModel {
    path: PathBuf,
    worker: ModelWorker,
}

struct ModelWorker {
    commands: SyncSender<ModelWorkerCommand>,
    messages: Receiver<ModelWorkerMessage>,
}

enum ModelWorkerCommand {
    Update {
        dragging: bool,
        pointer_position: Option<(f64, f64)>,
        window_size: (u32, u32),
        delta_time: f32,
    },
}

enum ModelWorkerMessage {
    Ready {
        path: PathBuf,
        name: String,
        drawables: Vec<Drawable>,
        decoded_textures: Vec<veloce_model::DecodedTexture>,
    },
    Frame {
        offset: [f32; 2],
        drawables: Vec<DrawableFrame>,
    },
    Failed(String),
}

#[derive(Default)]
struct TrackingMotion {
    horizontal: Spring,
    vertical: Spring,
    roll: Spring,
}

#[derive(Default)]
struct VeloceApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    model_path: Option<PathBuf>,
    model: Option<ActiveModel>,
    loading_model: Option<LoadingModel>,
    pending_model_path: Option<PathBuf>,
    pointer_position: Option<(f64, f64)>,
    dragging: bool,
    last_frame: Option<Instant>,
    egui_context: Option<egui::Context>,
    egui_state: Option<egui_winit::State>,
    last_error: Option<String>,
    target_fps: u32,
    measured_fps: f32,
    model_catalog: Option<ModelCatalog>,
}

struct ModelCatalog {
    managed_directory: PathBuf,
    roots: Vec<PathBuf>,
    models: Vec<PathBuf>,
    result_sender: Sender<std::result::Result<Vec<PathBuf>, String>>,
    result_receiver: Receiver<std::result::Result<Vec<PathBuf>, String>>,
    scan_in_progress: bool,
    last_scan: Option<Instant>,
}

impl ModelCatalog {
    fn new() -> Result<Self> {
        let app_data = app_data_directory()?;
        let managed_directory = app_data.join("models");
        fs::create_dir_all(&managed_directory).with_context(|| {
            format!(
                "Could not create model library {}",
                managed_directory.display()
            )
        })?;

        let roots_file = app_data.join("model-directories.json");
        let mut roots = vec![managed_directory.clone()];
        match fs::read_to_string(&roots_file) {
            Ok(contents) => {
                let saved_roots: Vec<String> =
                    serde_json::from_str(&contents).with_context(|| {
                        format!("Invalid model directory list {}", roots_file.display())
                    })?;
                for root in saved_roots.into_iter().map(PathBuf::from) {
                    if !roots.contains(&root) {
                        roots.push(root);
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("Could not read {}", roots_file.display()));
            }
        }

        let (result_sender, result_receiver) = mpsc::channel();
        Ok(Self {
            managed_directory,
            roots,
            models: Vec::new(),
            result_sender,
            result_receiver,
            scan_in_progress: false,
            last_scan: None,
        })
    }

    fn add_directory(&mut self, directory: &Path) -> Result<()> {
        if !directory.is_dir() {
            bail!("Model directory does not exist: {}", directory.display());
        }
        let directory = directory
            .canonicalize()
            .with_context(|| format!("Could not resolve {}", directory.display()))?;
        if !self.roots.contains(&directory) {
            self.roots.push(directory);
            let roots_file = app_data_directory()?.join("model-directories.json");
            let saved_roots: Vec<String> = self
                .roots
                .iter()
                .map(|root| root.to_string_lossy().into_owned())
                .collect();
            let contents = serde_json::to_vec_pretty(&saved_roots)
                .context("Could not serialize model directories")?;
            fs::write(&roots_file, contents)
                .with_context(|| format!("Could not save {}", roots_file.display()))?;
        }
        Ok(())
    }

    fn request_scan(&mut self, force: bool) {
        if self.scan_in_progress
            || (!force
                && self
                    .last_scan
                    .is_some_and(|last_scan| last_scan.elapsed() < Duration::from_secs(2)))
        {
            return;
        }

        self.last_scan = Some(Instant::now());
        self.scan_in_progress = true;
        let roots = self.roots.clone();
        let sender = self.result_sender.clone();
        std::thread::spawn(move || {
            let result = scan_model_directories(&roots).map_err(|error| format!("{error:#}"));
            let _ = sender.send(result);
        });
    }

    fn poll_scan(&mut self) -> Result<bool> {
        let mut changed = false;
        loop {
            match self.result_receiver.try_recv() {
                Ok(Ok(models)) => {
                    changed = self.models != models;
                    self.models = models;
                    self.scan_in_progress = false;
                }
                Ok(Err(error)) => {
                    self.scan_in_progress = false;
                    bail!("Could not scan model directories: {error}");
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.scan_in_progress = false;
                    bail!("Model directory scanner stopped unexpectedly");
                }
            }
        }
        Ok(changed)
    }
}

impl VeloceApp {
    fn open_model_path(&mut self, path: PathBuf) {
        if path.is_dir() {
            let result = self
                .model_catalog
                .as_mut()
                .context("Model library is not initialized")
                .and_then(|catalog| catalog.add_directory(&path));
            match result {
                Ok(()) => {
                    if let Some(catalog) = &mut self.model_catalog {
                        catalog.request_scan(true);
                    }
                    self.last_error = None;
                    info!("Added model directory {}", path.display());
                }
                Err(error) => {
                    error!("Could not add model directory: {error:#}");
                    self.last_error = Some(format!("No se pudo añadir la carpeta: {error:#}"));
                }
            }
            return;
        }

        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();

        if extension == "json" || extension == "zip" {
            self.load_model_path(path);
        } else {
            self.last_error = Some(
                "Formato no compatible. Abre model3.json, arrastra una carpeta o un ZIP."
                    .to_owned(),
            );
        }
    }

    fn load_model_path(&mut self, path: PathBuf) {
        if self.loading_model.is_some() {
            info!("Queued model {} after the current load", path.display());
            self.pending_model_path = Some(path);
            return;
        }

        self.start_model_load(path);
    }

    fn start_model_load(&mut self, path: PathBuf) {
        let is_zip = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("zip"));
        let managed_directory = self
            .model_catalog
            .as_ref()
            .map(|catalog| catalog.managed_directory.clone());
        let result = if is_zip && managed_directory.is_none() {
            Err(anyhow!("Model library is not initialized"))
        } else {
            ModelWorker::start(path.clone(), managed_directory.unwrap_or_default())
        };
        match result {
            Ok(worker) => {
                info!("Loading model in background: {}", path.display());
                self.loading_model = Some(LoadingModel { path, worker });
                self.last_error = None;
            }
            Err(error) => {
                error!("Could not start model loading: {error:#}");
                self.last_error = Some(format!("No se pudo iniciar la carga: {error:#}"));
            }
        }
    }

    fn poll_model_loading(&mut self) {
        let received = self
            .loading_model
            .as_ref()
            .map(|loading| loading.worker.messages.try_recv());

        match received {
            Some(Ok(message)) => {
                if let Some(pending_path) = self.pending_model_path.take() {
                    self.loading_model = None;
                    self.start_model_load(pending_path);
                    return;
                }

                match message {
                    ModelWorkerMessage::Ready {
                        path: loaded_path,
                        name,
                        drawables,
                        decoded_textures,
                    } => {
                        let Some(loading) = self.loading_model.take() else {
                            return;
                        };
                        let upload_result = self
                            .renderer
                            .as_mut()
                            .context("Renderer is not initialized")
                            .and_then(|renderer| {
                                renderer.upload_textures(&decoded_textures)?;
                                renderer.upload_drawables(&drawables)
                            });
                        match upload_result {
                            Ok(()) => {
                                info!("Loaded model {name}");
                                self.model_path = Some(loaded_path);
                                self.model = Some(ActiveModel {
                                    name,
                                    worker: Some(loading.worker),
                                });
                                self.last_error = None;
                            }
                            Err(error) => {
                                error!("Could not upload model to GPU: {error:#}");
                                self.last_error = Some(format!(
                                    "No se pudo preparar el modelo en GPU: {error:#}"
                                ));
                            }
                        }
                    }
                    ModelWorkerMessage::Failed(error) => {
                        self.loading_model = None;
                        error!("Model loading failed: {error}");
                        self.last_error = Some(format!("No se pudo cargar el modelo: {error}"));
                    }
                    ModelWorkerMessage::Frame { .. } => {
                        self.loading_model = None;
                        self.last_error =
                            Some("El cargador envió un frame antes de terminar.".to_owned());
                    }
                }
            }
            Some(Err(TryRecvError::Disconnected)) => {
                if let Some(pending_path) = self.pending_model_path.take() {
                    self.loading_model = None;
                    self.start_model_load(pending_path);
                } else {
                    self.loading_model = None;
                    self.last_error =
                        Some("El cargador del modelo se cerró inesperadamente.".to_owned());
                }
            }
            Some(Err(TryRecvError::Empty)) | None => {}
        }
    }

    fn poll_model_frame(&mut self) {
        let received = self
            .model
            .as_ref()
            .and_then(|model| model.worker.as_ref())
            .map(|worker| worker.messages.try_recv());

        match received {
            Some(Ok(ModelWorkerMessage::Frame { offset, drawables })) => {
                if let Some(renderer) = &mut self.renderer
                    && let Err(error) =
                        renderer.update_drawable_frames_with_offset(&drawables, offset)
                {
                    error!("Could not update model frame: {error:#}");
                    self.last_error = Some(format!("Error de actualización: {error:#}"));
                }
            }
            Some(Ok(ModelWorkerMessage::Failed(error))) => {
                if let Some(model) = &mut self.model {
                    model.worker = None;
                }
                error!("Model animation failed: {error}");
                self.last_error = Some(format!("Error de animación: {error}"));
            }
            Some(Ok(ModelWorkerMessage::Ready { .. })) => {
                if let Some(model) = &mut self.model {
                    model.worker = None;
                }
                self.last_error =
                    Some("El worker del modelo se reinició inesperadamente.".to_owned());
            }
            Some(Err(TryRecvError::Disconnected)) => {
                if let Some(model) = &mut self.model {
                    model.worker = None;
                }
            }
            Some(Err(TryRecvError::Empty)) | None => {}
        }
    }

    fn queue_model_update(
        &mut self,
        pointer_position: Option<(f64, f64)>,
        window_size: (u32, u32),
        delta_time: f32,
    ) {
        let Some(model) = &mut self.model else {
            return;
        };
        let Some(worker) = &model.worker else {
            return;
        };

        match worker.commands.try_send(ModelWorkerCommand::Update {
            dragging: self.dragging,
            pointer_position,
            window_size,
            delta_time,
        }) {
            Ok(()) | Err(TrySendError::Full(_)) => {}
            Err(TrySendError::Disconnected(_)) => {
                model.worker = None;
                self.last_error = Some("El worker de animación se cerró.".to_owned());
            }
        }
    }

    fn poll_model_catalog(&mut self) {
        if let Some(catalog) = &mut self.model_catalog {
            if let Err(error) = catalog.poll_scan() {
                error!("{error:#}");
                self.last_error = Some(format!("{error:#}"));
            }
            catalog.request_scan(false);
        }
    }
}

fn app_data_directory() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("APPDATA"))
        .map(PathBuf::from)
        .map(Ok)
        .unwrap_or_else(|| {
            std::env::current_dir()
                .context("Could not determine application data directory")
                .map(|path| path.join(".veloce"))
        })?;
    let directory = base.join("VELOCE");
    fs::create_dir_all(&directory)
        .with_context(|| format!("Could not create {}", directory.display()))?;
    Ok(directory)
}

fn scan_model_directories(roots: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut models = HashSet::new();
    let mut pending = roots.to_vec();

    while let Some(directory) = pending.pop() {
        if !directory.is_dir() {
            continue;
        }
        let entries = fs::read_dir(&directory)
            .with_context(|| format!("Could not read model directory {}", directory.display()))?;
        for entry in entries {
            let entry = entry
                .with_context(|| format!("Could not read an entry in {}", directory.display()))?;
            let path = entry.path();
            let file_type = entry.file_type().with_context(|| {
                format!("Could not inspect model directory entry {}", path.display())
            })?;
            if file_type.is_dir() {
                if !entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".velo-import-")
                {
                    pending.push(path);
                }
            } else if file_type.is_file() && is_model_json(&path) {
                models.insert(
                    path.canonicalize()
                        .with_context(|| format!("Could not resolve model {}", path.display()))?,
                );
            }
        }
    }

    let mut models: Vec<_> = models.into_iter().collect();
    models.sort_by(|left, right| {
        left.to_string_lossy()
            .to_lowercase()
            .cmp(&right.to_string_lossy().to_lowercase())
    });
    Ok(models)
}

fn is_model_json(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        name.to_string_lossy()
            .to_ascii_lowercase()
            .ends_with("model3.json")
    })
}

fn model_display_name(path: &Path) -> String {
    path.parent()
        .and_then(Path::file_name)
        .unwrap_or_else(|| path.file_name().unwrap_or_default())
        .to_string_lossy()
        .into_owned()
}

const MAX_ARCHIVE_ENTRIES: usize = 20_000;
const MAX_ARCHIVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

fn extract_model_archive(archive_path: &Path, library_directory: &Path) -> Result<PathBuf> {
    fs::create_dir_all(library_directory)
        .with_context(|| format!("Could not create {}", library_directory.display()))?;
    let file = File::open(archive_path)
        .with_context(|| format!("Could not open archive {}", archive_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("Invalid ZIP archive {}", archive_path.display()))?;

    if archive.len() > MAX_ARCHIVE_ENTRIES {
        bail!("ZIP contains too many entries ({})", archive.len());
    }

    let stem = archive_path
        .file_stem()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .unwrap_or("model");
    let safe_stem: String = stem
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("System clock is before UNIX epoch")?
        .as_nanos();
    let staging_directory = library_directory.join(format!(".velo-import-{safe_stem}-{nonce}"));
    let destination_directory = library_directory.join(format!("{safe_stem}-{nonce}"));
    fs::create_dir(&staging_directory).with_context(|| {
        format!(
            "Could not create temporary import directory {}",
            staging_directory.display()
        )
    })?;

    let extraction_result = (|| -> Result<()> {
        let mut extracted_bytes = 0u64;
        for index in 0..archive.len() {
            let entry = archive
                .by_index(index)
                .with_context(|| format!("Could not read ZIP entry {index}"))?;
            if entry.is_dir() {
                continue;
            }

            let relative_path = entry
                .enclosed_name()
                .context("ZIP contains an unsafe path")?;
            if relative_path
                .components()
                .any(|component| !matches!(component, Component::Normal(_)))
            {
                bail!("ZIP contains an unsafe path");
            }

            let declared_size = entry.size();
            if declared_size > MAX_ARCHIVE_BYTES.saturating_sub(extracted_bytes) {
                bail!("ZIP expands beyond the 2 GiB extraction limit");
            }

            let output_path = staging_directory.join(relative_path);
            if let Some(parent) = output_path.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("Could not create {}", parent.display()))?;
            }
            let mut output = File::options()
                .write(true)
                .create_new(true)
                .open(&output_path)
                .with_context(|| {
                    format!("Could not create extracted file {}", output_path.display())
                })?;
            let remaining = MAX_ARCHIVE_BYTES - extracted_bytes;
            let copied = std::io::copy(&mut entry.take(remaining + 1), &mut output)
                .with_context(|| format!("Could not extract {}", output_path.display()))?;
            if copied != declared_size || copied > remaining {
                bail!("ZIP entry has an unexpected extracted size");
            }
            extracted_bytes += copied;
        }
        Ok(())
    })();

    if let Err(error) = extraction_result {
        if let Err(cleanup_error) = fs::remove_dir_all(&staging_directory) {
            return Err(error).context(format!(
                "Could not clean temporary import directory {}: {cleanup_error}",
                staging_directory.display()
            ));
        }
        return Err(error);
    }

    fs::rename(&staging_directory, &destination_directory).with_context(|| {
        format!(
            "Could not finalize imported model in {}",
            destination_directory.display()
        )
    })?;
    Ok(destination_directory)
}

fn reveal_directory(path: &Path) -> Result<()> {
    #[cfg(target_os = "windows")]
    let mut command = {
        let mut command = Command::new("explorer.exe");
        command.arg(path);
        command
    };
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("open");
        command.arg(path);
        command
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut command = {
        let mut command = Command::new("xdg-open");
        command.arg(path);
        command
    };
    command
        .spawn()
        .with_context(|| format!("Could not open directory {}", path.display()))?;
    Ok(())
}

fn physics_number(value: &Value, field: &str) -> Result<f32> {
    let number = value
        .get(field)
        .and_then(Value::as_f64)
        .with_context(|| format!("Physics field {field} is missing or invalid"))?
        as f32;
    if !number.is_finite() {
        bail!("Physics field {field} is not finite");
    }
    Ok(number)
}

fn load_model(path: &Path) -> Result<(ModelInstance, Vec<veloce_model::DecodedTexture>)> {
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

    let parameters = cubism_model.parameters()?;

    info!(
        "Cubism model statistics: {} parameters | {} parts | {} drawables",
        parameters.len(),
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

    let physics = SecondaryPhysics::load(&report, &parameters)?;

    Ok((
        ModelInstance {
            model: cubism_model,
            parameters,
            drawables,
            physics,
            name: report.model_name,
        },
        decoded_textures,
    ))
}

impl ModelWorker {
    fn start(path: PathBuf, managed_directory: PathBuf) -> Result<Self> {
        let (command_sender, command_receiver) = mpsc::sync_channel(1);
        let (message_sender, message_receiver) = mpsc::sync_channel(1);

        std::thread::Builder::new()
            .name("veloce-model-worker".to_owned())
            .spawn(move || {
                let result =
                    (|| -> Result<(PathBuf, ModelInstance, Vec<veloce_model::DecodedTexture>)> {
                        let model_path = if path
                            .extension()
                            .and_then(|extension| extension.to_str())
                            .is_some_and(|extension| extension.eq_ignore_ascii_case("zip"))
                        {
                            let directory = extract_model_archive(&path, &managed_directory)?;
                            let models = scan_model_directories(&[directory])?;
                            let model_path = models
                                .first()
                                .context("ZIP contains no model3.json files")?
                                .clone();
                            if models.len() > 1 {
                                info!(
                                    "ZIP contains {} models; loading the first one",
                                    models.len()
                                );
                            }
                            model_path
                        } else {
                            path.clone()
                        };
                        let (instance, decoded_textures) = load_model(&model_path)?;
                        Ok((model_path, instance, decoded_textures))
                    })();

                let (model_path, mut instance, decoded_textures) = match result {
                    Ok(loaded) => loaded,
                    Err(error) => {
                        let _ =
                            message_sender.send(ModelWorkerMessage::Failed(format!("{error:#}")));
                        return;
                    }
                };
                let name = instance.name.clone();
                if message_sender
                    .send(ModelWorkerMessage::Ready {
                        path: model_path,
                        name,
                        drawables: instance.drawables.clone(),
                        decoded_textures,
                    })
                    .is_err()
                {
                    return;
                }

                let mut tracking = TrackingMotion::default();
                let animation_started = Instant::now();
                while let Ok(ModelWorkerCommand::Update {
                    dragging,
                    pointer_position,
                    window_size,
                    delta_time,
                }) = command_receiver.recv()
                {
                    let result = update_live_model(
                        &mut instance,
                        &mut tracking,
                        dragging,
                        pointer_position,
                        winit::dpi::PhysicalSize::new(window_size.0, window_size.1),
                        animation_started.elapsed().as_secs_f32(),
                        delta_time,
                    )
                    .and_then(|offset| {
                        instance.model.refresh_drawables(&mut instance.drawables)?;
                        Ok(offset)
                    });

                    match result {
                        Ok(offset) => {
                            let drawables = drawable_frames(&instance.drawables);
                            if message_sender
                                .send(ModelWorkerMessage::Frame { offset, drawables })
                                .is_err()
                            {
                                break;
                            }
                        }
                        Err(error) => {
                            let _ = message_sender
                                .send(ModelWorkerMessage::Failed(format!("{error:#}")));
                            break;
                        }
                    }
                }
            })
            .context("Could not start model loading thread")?;

        Ok(Self {
            commands: command_sender,
            messages: message_receiver,
        })
    }
}

fn drawable_frames(drawables: &[Drawable]) -> Vec<DrawableFrame> {
    drawables
        .iter()
        .map(|drawable| DrawableFrame {
            index: drawable.index,
            index_count: drawable.geometry.indices.len(),
            positions: drawable.geometry.positions.clone(),
            dynamic_flags: drawable.metadata.dynamic_flags,
            opacity: drawable.metadata.opacity,
            multiply_color: drawable.metadata.multiply_color,
            screen_color: drawable.metadata.screen_color,
        })
        .collect()
}

fn parameter_value(
    parameters: &[CubismParameter],
    id: &str,
    normalized: f32,
) -> Option<(usize, f32)> {
    let parameter = parameters.iter().find(|parameter| parameter.id == id)?;
    let midpoint = (parameter.minimum + parameter.maximum) * 0.5;
    let half_range = (parameter.maximum - parameter.minimum) * 0.5;
    Some((
        parameter.index,
        (midpoint + normalized.clamp(-1.0, 1.0) * half_range)
            .clamp(parameter.minimum, parameter.maximum),
    ))
}

fn set_normalized_parameter(
    model: &mut CubismModel,
    parameters: &[CubismParameter],
    id: &str,
    normalized: f32,
) -> Result<()> {
    if let Some((index, value)) = parameter_value(parameters, id, normalized) {
        model.set_parameter_value(index, value)?;
    }

    Ok(())
}

fn update_live_model(
    instance: &mut ModelInstance,
    tracking: &mut TrackingMotion,
    dragging: bool,
    pointer_position: Option<(f64, f64)>,
    window_size: winit::dpi::PhysicalSize<u32>,
    elapsed: f32,
    delta_time: f32,
) -> Result<[f32; 2]> {
    let pointer = pointer_position.unwrap_or((
        f64::from(window_size.width) * 0.5,
        f64::from(window_size.height) * 0.5,
    ));
    let pointer_x = ((pointer.0 / f64::from(window_size.width.max(1)) - 0.5) * 2.0) as f32;
    let pointer_y = -((pointer.1 / f64::from(window_size.height.max(1)) - 0.5) * 2.0) as f32;
    let target_x = if dragging { pointer_x * 0.55 } else { 0.0 };
    let target_y = if dragging { pointer_y * 0.4 } else { 0.0 };

    tracking
        .horizontal
        .advance(target_x, delta_time, DRAG_STIFFNESS, DRAG_DAMPING);
    tracking
        .vertical
        .advance(target_y, delta_time, DRAG_STIFFNESS, DRAG_DAMPING);
    tracking.roll.advance(
        tracking.horizontal.position * 0.4,
        delta_time,
        ROLL_STIFFNESS,
        ROLL_DAMPING,
    );

    let horizontal = tracking.horizontal.position.clamp(-1.0, 1.0);
    let vertical = tracking.vertical.position.clamp(-1.0, 1.0);
    let roll = tracking.roll.position.clamp(-1.0, 1.0);

    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamAngleX",
        horizontal,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamAngleY",
        vertical,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamAngleZ",
        roll,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamBodyAngleX",
        horizontal * 0.72,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamBodyAngleY",
        vertical * 0.45,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamBodyAngleZ",
        roll * 0.6,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamEyeBallX",
        pointer_x * 0.35,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamEyeBallY",
        pointer_y * 0.35,
    )?;

    let breath = (elapsed * 1.2).sin() * 0.5 + 0.5;
    if let Some(parameter) = instance
        .parameters
        .iter()
        .find(|parameter| parameter.id == "ParamBreath")
    {
        let value = parameter.minimum + breath * (parameter.maximum - parameter.minimum);
        instance.model.set_parameter_value(parameter.index, value)?;
    }

    let blink_phase = elapsed % 4.7;
    let blink = if blink_phase < 0.12 {
        (blink_phase / 0.12 * std::f32::consts::PI).sin()
    } else {
        0.0
    };

    for id in ["ParamEyeLOpen", "ParamEyeROpen"] {
        if let Some(parameter) = instance
            .parameters
            .iter()
            .find(|parameter| parameter.id == id)
        {
            let value =
                parameter.default_value + (parameter.minimum - parameter.default_value) * blink;
            instance.model.set_parameter_value(parameter.index, value)?;
        }
    }

    instance
        .physics
        .apply(&mut instance.model, &instance.parameters, delta_time)?;
    instance.model.update()?;

    Ok([horizontal, vertical])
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

        let renderer = match Renderer::new(window.clone()) {
            Ok(renderer) => renderer,
            Err(err) => {
                error!("Renderer initialization failed: {err:#}");
                event_loop.exit();
                return;
            }
        };

        let egui_context = egui::Context::default();
        egui_context.set_visuals(egui::Visuals::dark());
        let egui_state = egui_winit::State::new(
            egui_context.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            window.theme(),
            None,
        );
        self.egui_context = Some(egui_context);
        self.egui_state = Some(egui_state);
        self.renderer = Some(renderer);
        self.window = Some(window.clone());

        if self.model_catalog.is_none() {
            match ModelCatalog::new() {
                Ok(mut catalog) => {
                    info!("Model library: {}", catalog.managed_directory.display());
                    catalog.request_scan(true);
                    self.model_catalog = Some(catalog);
                }
                Err(error) => {
                    error!("Could not initialize model library: {error:#}");
                    self.last_error = Some(format!("No se pudo iniciar la biblioteca: {error:#}"));
                }
            }
        }

        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_secs_f64(1.0 / f64::from(self.target_fps.max(1))),
        ));

        if let Some(model_path) = self.model_path.clone() {
            self.open_model_path(model_path);
        } else {
            info!("No model specified. Use Abrir modelo / ZIP to load one.");
        }

        info!("VELOCE desktop initialized");

        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.clone() else {
            return;
        };

        if window.id() != window_id {
            return;
        }

        let ui_event_consumed = if let Some(egui_state) = &mut self.egui_state {
            let response = egui_state.on_window_event(&window, &event);
            response.consumed
        } else {
            false
        };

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

            WindowEvent::CursorMoved { position, .. } => {
                self.pointer_position = Some((position.x, position.y));
            }

            WindowEvent::DroppedFile(path) => {
                self.open_model_path(path);
                window.request_redraw();
            }

            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => match state {
                ElementState::Pressed if !ui_event_consumed => {
                    self.dragging = true;
                    window.request_redraw();
                }
                ElementState::Released => {
                    self.dragging = false;
                    window.request_redraw();
                }
                _ => {}
            },

            WindowEvent::Focused(false) => self.dragging = false,

            WindowEvent::RedrawRequested => {
                self.poll_model_catalog();
                self.poll_model_loading();
                self.poll_model_frame();
                let model_name = self
                    .model
                    .as_ref()
                    .map(|model| model.name.as_str())
                    .unwrap_or("Sin modelo cargado")
                    .to_owned();
                let loading_name = self
                    .loading_model
                    .as_ref()
                    .map(|loading| model_display_name(&loading.path));
                let last_error = self.last_error.clone();
                let dragging = self.dragging;
                let measured_fps = self.measured_fps;
                let mut selected_fps = self.target_fps;
                let mut choose_model = false;
                let mut choose_model_directory = false;
                let mut reveal_model_library = false;
                let mut selected_model_path = None;
                let model_choices = self
                    .model_catalog
                    .as_ref()
                    .map(|catalog| catalog.models.clone())
                    .unwrap_or_default();
                let loaded_model_path = self.model_path.clone();
                let model_library_path = self
                    .model_catalog
                    .as_ref()
                    .map(|catalog| catalog.managed_directory.clone());

                let context = self
                    .egui_context
                    .as_ref()
                    .expect("egui context initialized with the window");
                let raw_input = self
                    .egui_state
                    .as_mut()
                    .expect("egui state initialized with the window")
                    .take_egui_input(&window);
                let full_output = context.run(raw_input, |context| {
                    if context
                        .input(|input| input.modifiers.ctrl && input.key_pressed(egui::Key::O))
                    {
                        choose_model = true;
                    }

                    egui::TopBottomPanel::top("studio-toolbar").show(context, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .button("Abrir modelo / ZIP")
                                .on_hover_text("Abrir model3.json o importar un ZIP (Ctrl+O)")
                                .clicked()
                            {
                                choose_model = true;
                            }
                            if ui.button("Añadir carpeta").clicked() {
                                choose_model_directory = true;
                            }
                            if ui
                                .button("Carpeta de modelos")
                                .on_hover_text(
                                    model_library_path
                                        .as_deref()
                                        .map(|path| path.display().to_string())
                                        .unwrap_or_else(|| "Biblioteca no disponible".to_owned()),
                                )
                                .clicked()
                            {
                                reveal_model_library = true;
                            }
                            if !model_choices.is_empty() {
                                egui::ComboBox::from_id_salt("model-library")
                                    .selected_text(format!("Modelos ({})", model_choices.len()))
                                    .show_ui(ui, |ui| {
                                        for path in &model_choices {
                                            let label = model_display_name(path);
                                            if ui
                                                .selectable_label(
                                                    loaded_model_path.as_ref() == Some(path),
                                                    label,
                                                )
                                                .on_hover_text(path.display().to_string())
                                                .clicked()
                                            {
                                                selected_model_path = Some(path.clone());
                                            }
                                        }
                                    });
                            }
                            ui.separator();
                            ui.label(format!("Modelo: {model_name}"));
                            if let Some(loading_name) = &loading_name {
                                ui.colored_label(
                                    egui::Color32::LIGHT_BLUE,
                                    format!("Cargando: {loading_name}"),
                                );
                            }
                            ui.separator();
                            ui.label(if dragging {
                                "Arrastrando: mueve el cuerpo"
                            } else {
                                "Haz clic y arrastra el modelo"
                            });
                            egui::ComboBox::from_id_salt("fps-limit")
                                .selected_text(format!("{selected_fps} FPS"))
                                .show_ui(ui, |ui| {
                                    for fps in [25, 30, 60] {
                                        ui.selectable_value(
                                            &mut selected_fps,
                                            fps,
                                            format!("{fps} FPS"),
                                        );
                                    }
                                });
                            ui.label(format!("{measured_fps:.0} FPS"));
                        });

                        if let Some(error) = &last_error {
                            ui.colored_label(egui::Color32::LIGHT_RED, error);
                        }
                    });
                });

                if let Some(egui_state) = &mut self.egui_state {
                    egui_state.handle_platform_output(&window, full_output.platform_output);
                }
                let paint_jobs =
                    context.tessellate(full_output.shapes, full_output.pixels_per_point);
                self.target_fps = selected_fps;

                if choose_model {
                    let mut dialog = rfd::FileDialog::new()
                        .set_title("Selecciona un modelo Live2D o ZIP")
                        .add_filter("Modelo Live2D o ZIP", &["json", "zip"]);
                    if let Some(directory) = self.model_path.as_deref().and_then(Path::parent) {
                        dialog = dialog.set_directory(directory);
                    }

                    if let Some(path) = dialog.set_parent(window.as_ref()).pick_file() {
                        self.open_model_path(path);
                    }
                }

                if choose_model_directory
                    && let Some(directory) = rfd::FileDialog::new()
                        .set_title("Añadir carpeta con modelos Live2D")
                        .pick_folder()
                {
                    self.open_model_path(directory);
                }

                if reveal_model_library {
                    if let Some(directory) = model_library_path {
                        if let Err(error) = reveal_directory(&directory) {
                            error!("Could not open model library: {error:#}");
                            self.last_error =
                                Some(format!("No se pudo abrir la carpeta: {error:#}"));
                        }
                    }
                }

                if let Some(path) = selected_model_path {
                    self.load_model_path(path);
                }

                let now = Instant::now();
                let delta_time = self
                    .last_frame
                    .replace(now)
                    .map(|last| now.duration_since(last).as_secs_f32())
                    .unwrap_or(1.0 / 60.0)
                    .clamp(0.0, 0.05);
                if delta_time > 0.001 {
                    let instant_fps = 1.0 / delta_time;
                    self.measured_fps = if self.measured_fps <= 0.0 {
                        instant_fps
                    } else {
                        self.measured_fps * 0.85 + instant_fps * 0.15
                    };
                }

                let window_size = window.inner_size();
                self.queue_model_update(
                    self.pointer_position,
                    (window_size.width, window_size.height),
                    delta_time,
                );

                if let Some(renderer) = &mut self.renderer {
                    if let Err(err) = renderer.render_with_egui(
                        &paint_jobs,
                        &full_output.textures_delta,
                        full_output.pixels_per_point,
                    ) {
                        error!("Rendering failed: {err:#}");
                        event_loop.exit();
                    }
                }
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let frame_interval = Duration::from_secs_f64(1.0 / f64::from(self.target_fps.max(1)));
        let next_frame = self
            .last_frame
            .map(|last_frame| last_frame + frame_interval)
            .unwrap_or_else(|| Instant::now() + frame_interval);
        event_loop.set_control_flow(ControlFlow::WaitUntil(next_frame));

        if let Some(window) = &self.window {
            window.request_redraw();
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
        target_fps: 60,
        ..Default::default()
    };

    event_loop.run_app(&mut app)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn spring_smoothly_tracks_and_releases_drag_target() {
        let mut spring = Spring::default();
        spring.advance(1.0, 1.0 / 60.0, 90.0, 19.0);
        assert!(spring.position > 0.0 && spring.position < 1.0);

        for _ in 0..120 {
            spring.advance(1.0, 1.0 / 60.0, 90.0, 19.0);
        }
        assert!(spring.position > 0.95);

        for _ in 0..120 {
            spring.advance(0.0, 1.0 / 60.0, 90.0, 19.0);
        }
        assert!(spring.position.abs() < 0.05);
    }

    #[test]
    fn drag_spring_responds_within_a_few_frames() {
        let mut spring = Spring::default();
        for _ in 0..12 {
            spring.advance(1.0, 1.0 / 60.0, DRAG_STIFFNESS, DRAG_DAMPING);
        }
        assert!(spring.position > 0.75);
    }

    #[test]
    fn physics_graph_maps_model_input_to_secondary_output() {
        let parameters = vec![
            CubismParameter {
                index: 0,
                id: "ParamAngleX".to_owned(),
                value: 0.0,
                minimum: -30.0,
                maximum: 30.0,
                default_value: 0.0,
            },
            CubismParameter {
                index: 1,
                id: "ParamHairFront".to_owned(),
                value: 0.0,
                minimum: -1.0,
                maximum: 1.0,
                default_value: 0.0,
            },
        ];
        let json = serde_json::json!({
            "PhysicsSettings": [{
                "Input": [{
                    "Source": {"Id": "ParamAngleX"},
                    "Weight": 100,
                    "Reflect": false
                }],
                "Output": [{
                    "Destination": {"Id": "ParamHairFront"},
                    "VertexIndex": 0,
                    "Scale": 1.0,
                    "Weight": 100
                }],
                "Vertices": [{
                    "Delay": 0.5,
                    "Mobility": 0.7,
                    "Acceleration": 1.0
                }]
            }]
        });

        let physics = SecondaryPhysics::from_json(&json, &parameters).unwrap();
        assert_eq!(physics.outputs.len(), 1);
        assert_eq!(physics.outputs[0].parameter_index, 1);
        assert_eq!(physics.outputs[0].inputs[0].parameter_index, 0);
    }

    #[test]
    fn model_scanner_finds_nested_model_files() {
        let root = test_directory("model-scan");
        let model_directory = root.join("MyModel");
        fs::create_dir_all(&model_directory).unwrap();
        fs::write(model_directory.join("MyModel.model3.json"), b"{}").unwrap();

        let models = scan_model_directories(std::slice::from_ref(&root)).unwrap();
        assert_eq!(models.len(), 1);
        assert!(models[0].ends_with("MyModel.model3.json"));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn zip_import_extracts_nested_model_files() {
        let root = test_directory("zip-import");
        let archive_path = root.join("Avatar.zip");
        let mut archive = zip::ZipWriter::new(File::create(&archive_path).unwrap());
        archive
            .start_file(
                "Avatar/Avatar.model3.json",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(b"{}").unwrap();
        archive.finish().unwrap();

        let extracted = extract_model_archive(&archive_path, &root.join("library")).unwrap();
        assert_eq!(
            fs::read(extracted.join("Avatar/Avatar.model3.json")).unwrap(),
            b"{}"
        );

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn zip_import_rejects_parent_directory_entries() {
        let root = test_directory("zip-traversal");
        let archive_path = root.join("unsafe.zip");
        let mut archive = zip::ZipWriter::new(File::create(&archive_path).unwrap());
        archive
            .start_file(
                "../escape.model3.json",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        archive.write_all(b"{}").unwrap();
        archive.finish().unwrap();

        assert!(extract_model_archive(&archive_path, &root.join("library")).is_err());
        assert!(!root.join("escape.model3.json").exists());

        fs::remove_dir_all(root).unwrap();
    }

    fn test_directory(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("veloce-{name}-{nonce}"));
        fs::create_dir(&directory).unwrap();
        directory
    }
}
