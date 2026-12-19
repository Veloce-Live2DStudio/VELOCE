use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::{
    Arc,
    mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError},
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use mediapipe::{Category, FaceLandmarker, FaceLandmarkerResult, Image, ModelSource, Size};
use nokhwa::{
    Camera,
    pixel_format::RgbFormat,
    query,
    utils::{ApiBackend, RequestedFormat, RequestedFormatType, Resolution},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use veloce_live2d::{CubismModel, CubismParameter, Drawable, DrawableFrame};
use veloce_renderer::Renderer;

const DRAG_STIFFNESS: f32 = 240.0;
const DRAG_DAMPING: f32 = 32.0;
const ROLL_STIFFNESS: f32 = 150.0;
const ROLL_DAMPING: f32 = 24.0;
const PHYSICS_STIFFNESS_BASE: f32 = 72.0;
const PHYSICS_STIFFNESS_ACCELERATION: f32 = 8.0;
const PHYSICS_DAMPING_BASE: f32 = 7.0;
const PHYSICS_DAMPING_DELAY: f32 = 5.0;
const PHYSICS_DAMPING_MOBILITY: f32 = 2.0;
const PHYSICS_INERTIA_SECONDS: f32 = 0.12;
const PHYSICS_GRAVITY_STRENGTH: f32 = 0.08;
const PHYSICS_MAX_SPEED: f32 = 4.0;
const FACE_LANDMARKER_URL: &str = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";
const FACE_LANDMARKER_SHA256: [u8; 32] = [
    0x64, 0x18, 0x4e, 0x22, 0x9b, 0x26, 0x31, 0x07, 0xbc, 0x2b, 0x80, 0x4c, 0x66, 0x25, 0xdb, 0x13,
    0x41, 0xff, 0x2b, 0xb7, 0x31, 0x87, 0x4b, 0x0b, 0xcc, 0x2f, 0xe6, 0x54, 0x4e, 0x0b, 0xc9, 0xff,
];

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
    normalization: PhysicsRange,
}

#[derive(Clone, Copy)]
struct PhysicsRange {
    minimum: f32,
    default_value: f32,
    maximum: f32,
}

struct PhysicsOutput {
    parameter_index: usize,
    inputs: Vec<PhysicsInput>,
    scale: f32,
    weight: f32,
    reflect: bool,
    gravity: f32,
    stiffness: f32,
    damping: f32,
    previous_input: Option<f32>,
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
        let gravity_x = physics_force_component(json, "X", 0.0)?;
        let gravity_y = physics_force_component(json, "Y", -1.0)?;

        let mut physics = Self::default();

        for setting in settings {
            let normalization = setting.get("Normalization");
            let position_range = normalization
                .map(|value| physics_range(value, "Position"))
                .transpose()?
                .flatten();
            let angle_range = normalization
                .map(|value| physics_range(value, "Angle"))
                .transpose()?
                .flatten();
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
                    let input_type = input.get("Type").and_then(Value::as_str).unwrap_or("Angle");
                    let parameter_range = PhysicsRange {
                        minimum: parameter.minimum,
                        default_value: parameter.default_value,
                        maximum: parameter.maximum,
                    };
                    let normalization = match input_type {
                        "X" | "Y" => position_range.unwrap_or(parameter_range),
                        "Angle" => angle_range.unwrap_or(parameter_range),
                        _ => bail!("Physics input has an unsupported Type {input_type}"),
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
                        normalization,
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
                let output_type = output
                    .get("Type")
                    .and_then(Value::as_str)
                    .unwrap_or("Angle");
                let mut gravity = match output_type {
                    "X" => gravity_x,
                    "Y" | "Angle" => gravity_y,
                    _ => bail!("Physics output has an unsupported Type {output_type}"),
                };
                let reflect = output
                    .get("Reflect")
                    .map(|value| {
                        value
                            .as_bool()
                            .context("Physics output has an invalid Reflect")
                    })
                    .transpose()?
                    .unwrap_or(false);
                if reflect {
                    gravity = -gravity;
                }

                physics.outputs.push(PhysicsOutput {
                    parameter_index: parameter.index,
                    inputs: inputs
                        .iter()
                        .map(|input| PhysicsInput {
                            parameter_index: input.parameter_index,
                            weight: input.weight,
                            reflect: input.reflect,
                            normalization: input.normalization,
                        })
                        .collect(),
                    scale: physics_number(output, "Scale")?,
                    weight: physics_number(output, "Weight")? / 100.0,
                    reflect,
                    gravity,
                    stiffness: PHYSICS_STIFFNESS_BASE
                        + acceleration.clamp(0.0, 10.0) * PHYSICS_STIFFNESS_ACCELERATION,
                    damping: PHYSICS_DAMPING_BASE
                        + delay.clamp(0.0, 1.0) * PHYSICS_DAMPING_DELAY
                        + (1.0 - mobility.clamp(0.0, 1.0)) * PHYSICS_DAMPING_MOBILITY,
                    previous_input: None,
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
                let value = input_values[input.parameter_index]
                    .context("Physics input value was not sampled")?;
                let mut value = normalize_physics_input(value, input.normalization);
                if input.reflect {
                    value = -value;
                }
                let weight = input.weight / 100.0;
                weighted_input += value.clamp(-1.0, 1.0) * weight;
                total_weight += weight.abs();
            }

            let mut input = if total_weight > f32::EPSILON {
                (weighted_input / total_weight) * output.scale
            } else {
                0.0
            };
            if output.reflect {
                input = -input;
            }
            advance_physics_spring(
                &mut output.spring,
                input,
                &mut output.previous_input,
                output.gravity,
                output.scale,
                delta_time,
                output.stiffness,
                output.damping,
            );

            let parameter = parameters
                .get(output.parameter_index)
                .context("Physics output parameter index is invalid")?;
            let value = physics_output_value(parameter, output.spring.position, output.weight);
            model.set_parameter_value(output.parameter_index, value)?;
        }

        Ok(())
    }
}

fn physics_force_component(json: &Value, channel: &str, fallback: f32) -> Result<f32> {
    let Some(value) = json
        .pointer("/Meta/EffectiveForces/Gravity")
        .and_then(|gravity| gravity.get(channel))
    else {
        return Ok(fallback);
    };
    let value = value
        .as_f64()
        .with_context(|| format!("Physics gravity component {channel} is invalid"))?
        as f32;
    if !value.is_finite() {
        bail!("Physics gravity component {channel} is not finite");
    }
    Ok(value.clamp(-1.0, 1.0))
}

fn advance_physics_spring(
    spring: &mut Spring,
    input: f32,
    previous_input: &mut Option<f32>,
    gravity: f32,
    scale: f32,
    delta_time: f32,
    stiffness: f32,
    damping: f32,
) {
    let previous = previous_input.replace(input).unwrap_or(input);
    let delta_time = delta_time.clamp(1.0 / 240.0, 0.05);
    let input_velocity = (input - previous) / delta_time;
    let velocity_kick =
        (input_velocity * PHYSICS_INERTIA_SECONDS).clamp(-PHYSICS_MAX_SPEED, PHYSICS_MAX_SPEED);
    spring.velocity =
        (spring.velocity - velocity_kick).clamp(-PHYSICS_MAX_SPEED, PHYSICS_MAX_SPEED);
    let gravity_target =
        (gravity * PHYSICS_GRAVITY_STRENGTH * scale).clamp(-scale.abs(), scale.abs());
    spring.advance(gravity_target, delta_time, stiffness, damping);
}

fn physics_range(normalization: &Value, channel: &str) -> Result<Option<PhysicsRange>> {
    let Some(range) = normalization.get(channel) else {
        return Ok(None);
    };

    let parsed = PhysicsRange {
        minimum: physics_number(range, "Minimum")?,
        default_value: physics_number(range, "Default")?,
        maximum: physics_number(range, "Maximum")?,
    };
    if parsed.minimum >= parsed.default_value || parsed.default_value >= parsed.maximum {
        bail!("Physics {channel} normalization range is invalid");
    }

    Ok(Some(parsed))
}

fn normalize_physics_input(value: f32, range: PhysicsRange) -> f32 {
    let span = if value >= range.default_value {
        range.maximum - range.default_value
    } else {
        range.default_value - range.minimum
    };
    if span <= f32::EPSILON {
        return 0.0;
    }

    ((value - range.default_value) / span).clamp(-1.0, 1.0)
}

fn physics_output_value(parameter: &CubismParameter, output: f32, weight: f32) -> f32 {
    (parameter.default_value + output * weight).clamp(parameter.minimum, parameter.maximum)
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
        face_tracking: bool,
        face_motion: Option<FaceMotion>,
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
    // Head and body follow the active input through separate spring responses.
    horizontal: Spring,
    vertical: Spring,
    body_horizontal: Spring,
    body_vertical: Spring,
    roll: Spring,
}

#[derive(Clone, Copy, Default)]
struct FacePose {
    x: f32,
    y: f32,
    yaw: f32,
    pitch: f32,
    roll: f32,
    mouth_open: f32,
    eye_blink_left: f32,
    eye_blink_right: f32,
}

#[derive(Clone, Copy, Default)]
struct FaceMotion {
    x: f32,
    y: f32,
    yaw: f32,
    pitch: f32,
    roll: f32,
    mouth_open: f32,
    eye_blink_left: f32,
    eye_blink_right: f32,
}

enum FaceTrackingCommand {
    Stop,
}

enum FaceTrackingMessage {
    Status(String),
    Pose(FacePose),
    Lost,
    Failed(String),
    Stopped,
}

struct FaceTrackingWorker {
    commands: Sender<FaceTrackingCommand>,
    messages: Receiver<FaceTrackingMessage>,
    thread: Option<JoinHandle<()>>,
}

impl FaceTrackingWorker {
    fn start() -> Result<Self> {
        let (command_sender, command_receiver) = mpsc::channel();
        let (message_sender, message_receiver) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("veloce-face-tracking".to_owned())
            .spawn(move || {
                if let Err(error) = run_face_tracking(&command_receiver, &message_sender) {
                    let _ = message_sender.send(FaceTrackingMessage::Failed(format!("{error:#}")));
                }
                let _ = message_sender.send(FaceTrackingMessage::Stopped);
            })
            .context("Could not start face-tracking worker")?;

        Ok(Self {
            commands: command_sender,
            messages: message_receiver,
            thread: Some(worker),
        })
    }

    fn stop(&self) {
        let _ = self.commands.send(FaceTrackingCommand::Stop);
    }

    fn join(&mut self) -> thread::Result<()> {
        self.thread.take().map(JoinHandle::join).unwrap_or(Ok(()))
    }
}

impl Drop for FaceTrackingWorker {
    fn drop(&mut self) {
        self.stop();
        let _ = self.join();
    }
}

fn run_face_tracking(
    commands: &Receiver<FaceTrackingCommand>,
    messages: &Sender<FaceTrackingMessage>,
) -> Result<()> {
    messages
        .send(FaceTrackingMessage::Status(
            "Preparando el modelo facial local...".to_owned(),
        ))
        .context("Face-tracking UI has closed")?;
    let model_path = ensure_face_landmarker_model()?;
    if matches!(
        commands.try_recv(),
        Ok(FaceTrackingCommand::Stop) | Err(TryRecvError::Disconnected)
    ) {
        return Ok(());
    }

    let mut landmarker = FaceLandmarker::builder(ModelSource::path(model_path))
        .num_faces(std::num::NonZeroU32::new(1).context("Invalid face count")?)
        .output_blendshapes(true)
        .output_transformation_matrixes(true)
        .build()
        .context("Could not initialize the local MediaPipe face landmarker")?;

    let cameras = query(ApiBackend::MediaFoundation).context("Could not list Windows cameras")?;
    let camera_info = cameras.first().context("No Windows camera is available")?;
    let camera_name = camera_info.human_name();
    let mut camera = Camera::new(
        camera_info.index().clone(),
        RequestedFormat::new::<RgbFormat>(RequestedFormatType::HighestResolution(Resolution::new(
            640, 480,
        ))),
    )
    .context("Could not open the selected camera")?;
    camera
        .open_stream()
        .context("Could not start the camera stream")?;

    messages
        .send(FaceTrackingMessage::Status(format!(
            "Cámara activa: {camera_name}"
        )))
        .context("Face-tracking UI has closed")?;
    let mut face_was_detected = false;

    loop {
        match commands.try_recv() {
            Ok(FaceTrackingCommand::Stop) | Err(TryRecvError::Disconnected) => {
                camera
                    .stop_stream()
                    .context("Could not stop the camera stream")?;
                break;
            }
            Err(TryRecvError::Empty) => {}
        }

        let frame = camera.frame().context("Could not read a camera frame")?;
        let rgb = frame
            .decode_image::<RgbFormat>()
            .context("Could not decode a camera frame as RGB")?;
        let image = Image::from_rgb(
            Size {
                width: rgb.width(),
                height: rgb.height(),
            },
            rgb.as_raw(),
        )
        .context("Could not prepare a camera frame for face tracking")?;
        match face_pose_from_result(&landmarker.detect(&image)?)? {
            Some(pose) => {
                messages
                    .send(FaceTrackingMessage::Pose(pose))
                    .context("Face-tracking UI has closed")?;
                face_was_detected = true;
            }
            None if face_was_detected => {
                messages
                    .send(FaceTrackingMessage::Lost)
                    .context("Face-tracking UI has closed")?;
                face_was_detected = false;
            }
            None => {}
        }
    }

    Ok(())
}

fn ensure_face_landmarker_model() -> Result<PathBuf> {
    let directory = app_data_directory()?.join("face-tracking");
    fs::create_dir_all(&directory)
        .with_context(|| format!("Could not create {}", directory.display()))?;
    let path = directory.join("face_landmarker.task");

    match fs::read(&path) {
        Ok(model) => {
            verify_face_landmarker_model(&model)
                .with_context(|| format!("Invalid face model {}", path.display()))?;
            return Ok(path);
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| format!("Could not read {}", path.display()));
        }
    }

    info!("Downloading the official MediaPipe face landmarker model");
    let response = ureq::get(FACE_LANDMARKER_URL)
        .call()
        .context("Could not download the face-landmarker model")?;
    let model = response
        .into_body()
        .with_config()
        .limit(16 * 1024 * 1024)
        .read_to_vec()
        .context("Could not read the face-landmarker model download")?;
    verify_face_landmarker_model(&model)?;

    let temporary_path = path.with_extension("task.tmp");
    fs::write(&temporary_path, model)
        .with_context(|| format!("Could not write {}", temporary_path.display()))?;
    fs::rename(&temporary_path, &path)
        .with_context(|| format!("Could not finalize {}", path.display()))?;
    Ok(path)
}

fn verify_face_landmarker_model(model: &[u8]) -> Result<()> {
    let actual: [u8; 32] = Sha256::digest(model).into();
    if actual != FACE_LANDMARKER_SHA256 {
        bail!("Face-landmarker model checksum does not match the pinned official model");
    }
    Ok(())
}

fn face_pose_from_result(result: &FaceLandmarkerResult) -> Result<Option<FacePose>> {
    let Some(landmarks) = result.landmarks.first() else {
        return Ok(None);
    };
    let nose = landmarks
        .get(1)
        .context("Face landmarker returned no nose landmark")?
        .point;
    let matrix = result
        .transformation_matrixes
        .first()
        .context("Face landmarker returned no head transform")?;
    let blendshapes = result
        .blendshapes
        .first()
        .map(Vec::as_slice)
        .unwrap_or_default();

    let yaw = matrix.get(0, 2).atan2(matrix.get(2, 2));
    let pitch =
        (-matrix.get(1, 2)).atan2((matrix.get(1, 0).powi(2) + matrix.get(1, 1).powi(2)).sqrt());
    let roll = matrix.get(1, 0).atan2(matrix.get(1, 1));
    let pose = FacePose {
        x: (nose.x() - 0.5) * 2.0,
        y: (0.5 - nose.y()) * 2.0,
        yaw,
        pitch,
        roll,
        mouth_open: normalized_mouth_open(blendshape_score(blendshapes, "jawOpen")),
        eye_blink_left: blendshape_score(blendshapes, "eyeBlinkLeft"),
        eye_blink_right: blendshape_score(blendshapes, "eyeBlinkRight"),
    };
    if [
        pose.x,
        pose.y,
        pose.yaw,
        pose.pitch,
        pose.roll,
        pose.mouth_open,
        pose.eye_blink_left,
        pose.eye_blink_right,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        bail!("Face landmarker produced a non-finite pose");
    }

    Ok(Some(pose))
}

fn blendshape_score(blendshapes: &[Category], name: &str) -> f32 {
    blendshapes
        .iter()
        .find(|category| category.category_name.as_deref() == Some(name))
        .map(|category| category.score.get().clamp(0.0, 1.0))
        .unwrap_or(0.0)
}

fn normalized_mouth_open(score: f32) -> f32 {
    ((score - 0.08) / 0.42).clamp(0.0, 1.0)
}

fn face_motion_from_pose(pose: FacePose, center: FacePose, sensitivity: f32) -> FaceMotion {
    let sensitivity = sensitivity.clamp(0.25, 2.0);
    FaceMotion {
        x: ((pose.x - center.x) * 1.6 * sensitivity).clamp(-1.0, 1.0),
        y: ((pose.y - center.y) * 1.6 * sensitivity).clamp(-1.0, 1.0),
        yaw: (-wrap_angle(pose.yaw - center.yaw) / 0.7 * sensitivity).clamp(-1.0, 1.0),
        pitch: (-wrap_angle(pose.pitch - center.pitch) / 0.6 * sensitivity).clamp(-1.0, 1.0),
        roll: (wrap_angle(pose.roll - center.roll) / 0.55 * sensitivity).clamp(-1.0, 1.0),
        mouth_open: pose.mouth_open.clamp(0.0, 1.0),
        eye_blink_left: pose.eye_blink_left.clamp(0.0, 1.0),
        eye_blink_right: pose.eye_blink_right.clamp(0.0, 1.0),
    }
}

fn wrap_angle(angle: f32) -> f32 {
    (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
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
    face_tracking_enabled: bool,
    face_tracking_status: String,
    face_tracking_pose: Option<FacePose>,
    face_tracking_center: Option<FacePose>,
    face_tracking_sensitivity: f32,
    face_tracking_worker: Option<FaceTrackingWorker>,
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
    fn set_face_tracking_enabled(&mut self, enabled: bool) {
        if enabled {
            if self.face_tracking_worker.is_some() {
                return;
            }

            match FaceTrackingWorker::start() {
                Ok(worker) => {
                    self.face_tracking_worker = Some(worker);
                    self.face_tracking_enabled = true;
                    self.face_tracking_pose = None;
                    self.face_tracking_center = None;
                    self.face_tracking_status = "Iniciando seguimiento facial...".to_owned();
                    self.last_error = None;
                }
                Err(error) => {
                    error!("Could not start face tracking: {error:#}");
                    self.face_tracking_status = format!("Error: {error:#}");
                    self.last_error =
                        Some(format!("No se pudo iniciar el face tracking: {error:#}"));
                }
            }
        } else {
            self.face_tracking_enabled = false;
            self.face_tracking_pose = None;
            self.face_tracking_status = "Seguimiento desactivado".to_owned();
            if let Some(worker) = &self.face_tracking_worker {
                worker.stop();
            }
        }
    }

    fn poll_face_tracking(&mut self) {
        let mut stopped = false;
        if let Some(worker) = &self.face_tracking_worker {
            loop {
                match worker.messages.try_recv() {
                    Ok(FaceTrackingMessage::Status(status)) if self.face_tracking_enabled => {
                        self.face_tracking_status = status;
                    }
                    Ok(FaceTrackingMessage::Status(_)) => {}
                    Ok(FaceTrackingMessage::Pose(pose)) if self.face_tracking_enabled => {
                        if self.face_tracking_center.is_none() {
                            self.face_tracking_center = Some(pose);
                        }
                        self.face_tracking_pose = Some(pose);
                        self.face_tracking_status = "Rostro detectado".to_owned();
                    }
                    Ok(FaceTrackingMessage::Pose(_)) => {}
                    Ok(FaceTrackingMessage::Lost) => {
                        self.face_tracking_pose = None;
                        if self.face_tracking_enabled {
                            self.face_tracking_status = "Buscando rostro...".to_owned();
                        }
                    }
                    Ok(FaceTrackingMessage::Failed(message)) => {
                        error!("Face tracking failed: {message}");
                        self.face_tracking_enabled = false;
                        self.face_tracking_pose = None;
                        self.face_tracking_status = format!("Error: {message}");
                        self.last_error = Some(format!("Falló el face tracking: {message}"));
                    }
                    Ok(FaceTrackingMessage::Stopped) => {
                        stopped = true;
                        break;
                    }
                    Err(TryRecvError::Disconnected) => {
                        stopped = true;
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                }
            }
        }

        if stopped
            && let Some(mut worker) = self.face_tracking_worker.take()
            && worker.join().is_err()
        {
            error!("Face-tracking worker panicked");
            self.face_tracking_enabled = false;
            self.face_tracking_status = "El worker de cámara se cerró inesperadamente.".to_owned();
            self.last_error = Some(self.face_tracking_status.clone());
        }
    }

    fn calibrate_face_tracking(&mut self) {
        if let Some(pose) = self.face_tracking_pose {
            self.face_tracking_center = Some(pose);
            self.face_tracking_status = "Centro facial calibrado".to_owned();
        }
    }

    fn adjust_model_zoom(&mut self, steps: f32) {
        if let Some(renderer) = &mut self.renderer {
            let zoom = renderer.zoom() * 1.12_f32.powf(steps);
            if let Err(error) = renderer.set_zoom(zoom) {
                error!("Could not change model zoom: {error:#}");
                self.last_error = Some(format!("No se pudo cambiar el zoom: {error:#}"));
            }
        }
    }

    fn reset_model_zoom(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.reset_view();
        }
    }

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
                                renderer.upload_drawables(&drawables)?;
                                renderer.set_zoom(1.0)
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
            dragging: self.dragging
                && !self.face_tracking_enabled
                && self
                    .renderer
                    .as_ref()
                    .map(|renderer| renderer.zoom() <= 1.0)
                    .unwrap_or(true),
            pointer_position,
            face_tracking: self.face_tracking_enabled,
            face_motion: self.face_tracking_pose.zip(self.face_tracking_center).map(
                |(pose, center)| {
                    face_motion_from_pose(pose, center, self.face_tracking_sensitivity)
                },
            ),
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
                    face_tracking,
                    face_motion,
                    window_size,
                    delta_time,
                }) = command_receiver.recv()
                {
                    let result = update_live_model(
                        &mut instance,
                        &mut tracking,
                        dragging,
                        pointer_position,
                        face_tracking,
                        face_motion,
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
    face_tracking: bool,
    face_motion: Option<FaceMotion>,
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
    let face = face_motion.unwrap_or_default();
    let target_x = if face_tracking {
        (face.yaw * 0.85 + face.x * 0.3).clamp(-1.0, 1.0)
    } else if dragging {
        pointer_x * 0.55
    } else {
        0.0
    };
    let target_y = if face_tracking {
        (face.pitch * 0.85 + face.y * 0.3).clamp(-1.0, 1.0)
    } else if dragging {
        pointer_y * 0.7
    } else {
        0.0
    };
    let body_target_x = if face_tracking {
        face.x * 0.18
    } else if dragging {
        pointer_x * 0.18
    } else {
        0.0
    };
    let body_target_y = if face_tracking {
        face.y * 0.12
    } else if dragging {
        pointer_y * 0.12
    } else {
        0.0
    };

    tracking
        .horizontal
        .advance(target_x, delta_time, DRAG_STIFFNESS, DRAG_DAMPING);
    tracking
        .vertical
        .advance(target_y, delta_time, DRAG_STIFFNESS, DRAG_DAMPING);
    tracking
        .body_horizontal
        .advance(body_target_x, delta_time, 60.0, 18.0);
    tracking
        .body_vertical
        .advance(body_target_y, delta_time, 55.0, 17.0);
    tracking.roll.advance(
        if face_tracking {
            face.roll * 0.7
        } else {
            tracking.horizontal.position * 0.32 + tracking.body_horizontal.velocity * 0.002
        },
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
        tracking.body_horizontal.position.clamp(-1.0, 1.0) * 0.72,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamBodyAngleY",
        tracking.body_vertical.position.clamp(-1.0, 1.0) * 0.45,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamBodyAngleZ",
        roll * 0.6 + tracking.body_horizontal.velocity.clamp(-2.0, 2.0) * 0.015,
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamEyeBallX",
        if face_tracking {
            face.yaw * 0.18 + face.x * 0.12
        } else if dragging {
            pointer_x * 0.35
        } else {
            0.0
        },
    )?;
    set_normalized_parameter(
        &mut instance.model,
        &instance.parameters,
        "ParamEyeBallY",
        if face_tracking {
            face.pitch * 0.18 + face.y * 0.12
        } else if dragging {
            pointer_y * 0.35
        } else {
            0.0
        },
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
    let automatic_blink = if blink_phase < 0.12 {
        (blink_phase / 0.12 * std::f32::consts::PI).sin()
    } else {
        0.0
    };

    for (id, face_blink) in [
        ("ParamEyeLOpen", face.eye_blink_left),
        ("ParamEyeROpen", face.eye_blink_right),
    ] {
        if let Some(parameter) = instance
            .parameters
            .iter()
            .find(|parameter| parameter.id == id)
        {
            let face_blink = if face_tracking { face_blink } else { 0.0 };
            let blink = automatic_blink.max(face_blink);
            let value =
                parameter.default_value + (parameter.minimum - parameter.default_value) * blink;
            instance.model.set_parameter_value(parameter.index, value)?;
        }
    }

    if let Some(parameter) = instance
        .parameters
        .iter()
        .find(|parameter| parameter.id == "ParamMouthOpenY")
    {
        let mouth_open = if face_tracking { face.mouth_open } else { 0.0 };
        let value =
            parameter.default_value + mouth_open * (parameter.maximum - parameter.default_value);
        instance.model.set_parameter_value(parameter.index, value)?;
    }

    instance
        .physics
        .apply(&mut instance.model, &instance.parameters, delta_time)?;
    instance.model.update()?;

    Ok(if face_tracking {
        [face.x, face.y]
    } else {
        [horizontal, vertical]
    })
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
                if self.dragging
                    && self
                        .renderer
                        .as_ref()
                        .is_some_and(|renderer| renderer.zoom() > 1.0)
                    && let Some(previous) = self.pointer_position
                    && let Some(renderer) = &mut self.renderer
                    && let Err(error) = renderer.pan_by_pixels([
                        (position.x - previous.0) as f32,
                        (position.y - previous.1) as f32,
                    ])
                {
                    error!("Could not pan zoomed model: {error:#}");
                    self.last_error = Some(format!("No se pudo desplazar el modelo: {error:#}"));
                }
                self.pointer_position = Some((position.x, position.y));
            }

            WindowEvent::MouseWheel { delta, .. } if !ui_event_consumed => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, vertical) => vertical,
                    MouseScrollDelta::PixelDelta(position) => (position.y / 100.0) as f32,
                };
                if steps != 0.0 {
                    self.adjust_model_zoom(steps);
                    window.request_redraw();
                }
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
                self.poll_face_tracking();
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
                let face_tracking_enabled = self.face_tracking_enabled;
                let face_tracking_status = self.face_tracking_status.clone();
                let face_detected = self.face_tracking_pose.is_some();
                let mut selected_face_sensitivity = self.face_tracking_sensitivity;
                let mut selected_fps = self.target_fps;
                let zoom = self.renderer.as_ref().map(Renderer::zoom).unwrap_or(1.0);
                let panning = dragging && zoom > 1.0;
                let mut zoom_steps = 0.0f32;
                let mut reset_zoom = false;
                let mut choose_model = false;
                let mut choose_model_directory = false;
                let mut reveal_model_library = false;
                let mut selected_model_path = None;
                let mut requested_face_tracking = None;
                let mut calibrate_face = false;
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
                            ui.label(if panning {
                                "Arrastrando: desplaza la vista"
                            } else if face_tracking_enabled {
                                "Seguimiento facial activo"
                            } else if dragging {
                                "Arrastrando: mueve el cuerpo"
                            } else {
                                "Haz clic y arrastra el modelo; con zoom, desplaza la vista"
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
                            ui.separator();
                            if ui.small_button("-").on_hover_text("Alejar").clicked() {
                                zoom_steps = -1.0;
                            }
                            ui.label(format!("Zoom: {:.0}%", zoom * 100.0));
                            if ui.small_button("+").on_hover_text("Acercar").clicked() {
                                zoom_steps = 1.0;
                            }
                            if ui
                                .button("Ajustar")
                                .on_hover_text("Restablecer zoom")
                                .clicked()
                            {
                                reset_zoom = true;
                            }
                        });

                        if let Some(error) = &last_error {
                            ui.colored_label(egui::Color32::LIGHT_RED, error);
                        }
                    });

                    egui::SidePanel::left("face-tracking-panel")
                        .resizable(false)
                        .default_width(230.0)
                        .show(context, |ui| {
                            ui.heading("Movimiento");
                            ui.label("Seguimiento facial");
                            ui.separator();

                            let mut enabled = face_tracking_enabled;
                            if ui
                                .checkbox(&mut enabled, "Activar face tracking")
                                .changed()
                            {
                                requested_face_tracking = Some(enabled);
                            }

                            ui.horizontal(|ui| {
                                let status_color = if face_tracking_enabled && face_detected {
                                    egui::Color32::LIGHT_GREEN
                                } else if face_tracking_enabled {
                                    egui::Color32::YELLOW
                                } else {
                                    egui::Color32::GRAY
                                };
                                ui.colored_label(status_color, "●");
                                ui.label(&face_tracking_status);
                            });

                            if ui
                                .add_enabled(face_detected, egui::Button::new("Calibrar al centro"))
                                .clicked()
                            {
                                calibrate_face = true;
                            }

                            ui.add(
                                egui::Slider::new(&mut selected_face_sensitivity, 0.25..=2.0)
                                    .text("Sensibilidad"),
                            );

                            ui.separator();
                            ui.label(
                                "La cámara y el análisis facial funcionan localmente. Las imágenes no se guardan ni se envían.",
                            );
                            ui.small(
                                "La primera activación descarga el runtime y el modelo facial.",
                            );
                            ui.small(
                                "Sin seguimiento facial, puedes arrastrar el modelo con el ratón.",
                            );
                        });
                });

                if let Some(egui_state) = &mut self.egui_state {
                    egui_state.handle_platform_output(&window, full_output.platform_output);
                }
                let paint_jobs =
                    context.tessellate(full_output.shapes, full_output.pixels_per_point);
                self.target_fps = selected_fps;
                self.face_tracking_sensitivity = selected_face_sensitivity;
                if let Some(enabled) = requested_face_tracking {
                    self.set_face_tracking_enabled(enabled);
                }
                if calibrate_face {
                    self.calibrate_face_tracking();
                }
                if reset_zoom {
                    self.reset_model_zoom();
                } else if zoom_steps != 0.0 {
                    self.adjust_model_zoom(zoom_steps);
                }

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
        face_tracking_status: "Seguimiento desactivado".to_owned(),
        face_tracking_sensitivity: 1.0,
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
    fn face_motion_is_calibrated_clamped_and_wraps_angles() {
        let center = FacePose {
            yaw: std::f32::consts::PI - 0.1,
            ..FacePose::default()
        };
        let pose = FacePose {
            x: 0.7,
            y: -0.5,
            yaw: -std::f32::consts::PI + 0.1,
            pitch: 0.6,
            roll: -0.55,
            mouth_open: 0.75,
            eye_blink_left: 0.8,
            eye_blink_right: 0.4,
        };

        let motion = face_motion_from_pose(pose, center, 1.0);
        assert_eq!(motion.x, 1.0);
        assert!((motion.y + 0.8).abs() < 0.001);
        assert!((motion.yaw + 0.2 / 0.7).abs() < 0.001);
        assert_eq!(motion.pitch, -1.0);
        assert!((motion.roll + 1.0).abs() < 0.001);
        assert_eq!(motion.mouth_open, 0.75);
        assert_eq!(motion.eye_blink_left, 0.8);
        assert_eq!(motion.eye_blink_right, 0.4);
    }

    #[test]
    fn mouth_open_score_maps_to_a_usable_opening_range() {
        assert_eq!(normalized_mouth_open(0.08), 0.0);
        assert!((normalized_mouth_open(0.29) - 0.5).abs() < 0.001);
        assert_eq!(normalized_mouth_open(0.8), 1.0);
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
    fn physics_inputs_use_their_declared_normalization_channel() {
        let parameters = vec![
            CubismParameter {
                index: 0,
                id: "ParamAngleX".to_owned(),
                value: 10.0,
                minimum: -30.0,
                maximum: 30.0,
                default_value: 0.0,
            },
            CubismParameter {
                index: 1,
                id: "ParamHair".to_owned(),
                value: 0.0,
                minimum: -30.0,
                maximum: 30.0,
                default_value: 0.0,
            },
        ];
        let json = serde_json::json!({
            "PhysicsSettings": [{
                "Input": [{
                    "Source": {"Id": "ParamAngleX"},
                    "Type": "X",
                    "Weight": 100,
                    "Reflect": false
                }],
                "Output": [{
                    "Destination": {"Id": "ParamHair"},
                    "VertexIndex": 0,
                    "Scale": 1.0,
                    "Weight": 100,
                    "Reflect": true
                }],
                "Vertices": [{
                    "Delay": 0.5,
                    "Mobility": 0.7,
                    "Acceleration": 1.0
                }],
                "Normalization": {
                    "Position": {"Minimum": -20, "Default": 0, "Maximum": 20},
                    "Angle": {"Minimum": -40, "Default": 0, "Maximum": 40}
                }
            }]
        });

        let physics = SecondaryPhysics::from_json(&json, &parameters).unwrap();
        let input = &physics.outputs[0].inputs[0];
        assert_eq!(input.normalization.maximum, 20.0);
        assert_eq!(normalize_physics_input(10.0, input.normalization), 0.5);
        assert!(physics.outputs[0].reflect);
    }

    #[test]
    fn physics_output_scale_is_applied_in_parameter_units() {
        let parameter = CubismParameter {
            index: 0,
            id: "ParamAngleY2".to_owned(),
            value: 0.0,
            minimum: -30.0,
            maximum: 30.0,
            default_value: 0.0,
        };

        assert_eq!(physics_output_value(&parameter, 12.0, 1.0), 12.0);
        assert_eq!(physics_output_value(&parameter, 12.0, 0.5), 6.0);
    }

    #[test]
    fn secondary_physics_springs_rebound_after_motion_stops() {
        let mut spring = Spring::default();
        for _ in 0..18 {
            spring.advance(1.0, 1.0 / 60.0, 80.0, 11.9);
        }
        assert!(spring.position > 0.9);

        for _ in 0..30 {
            spring.advance(0.0, 1.0 / 60.0, 80.0, 11.9);
        }
        assert!(spring.position < 0.0);
    }

    #[test]
    fn secondary_physics_settles_under_gravity_while_input_is_held() {
        let mut spring = Spring::default();
        let mut previous_input = Some(0.0);
        advance_physics_spring(
            &mut spring,
            0.7,
            &mut previous_input,
            -1.0,
            1.0,
            1.0 / 60.0,
            80.0,
            18.0,
        );
        assert!(spring.position < 0.0);

        for _ in 0..180 {
            advance_physics_spring(
                &mut spring,
                0.7,
                &mut previous_input,
                -1.0,
                1.0,
                1.0 / 60.0,
                80.0,
                18.0,
            );
        }
        assert!((spring.position + PHYSICS_GRAVITY_STRENGTH).abs() < 0.01);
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
