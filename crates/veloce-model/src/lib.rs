use anyhow::{Context, Result, bail};
use image::ImageReader;
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ModelResource {
    pub kind: String,
    pub relative_path: String,
    pub full_path: PathBuf,
    pub exists: bool,
}

#[derive(Debug, Clone)]
pub struct ModelTexture {
    /// Position in FileReferences.Textures.
    /// This must match the texture indices returned by Cubism Core.
    pub index: usize,
    pub relative_path: String,
    pub full_path: PathBuf,
    pub exists: bool,
}

#[derive(Debug, Clone)]
pub struct DecodedTexture {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

impl ModelTexture {
    pub fn decode_rgba8(&self) -> Result<DecodedTexture> {
        let image = ImageReader::open(&self.full_path)
            .with_context(|| format!("Could not open texture {}", self.full_path.display()))?
            .decode()
            .with_context(|| format!("Could not decode texture {}", self.full_path.display()))?;

        let rgba = image.into_rgba8();

        let (width, height) = rgba.dimensions();

        if width == 0 || height == 0 {
            bail!("Texture has invalid dimensions");
        }

        let expected_size = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .context("Texture dimensions overflow")?;

        let rgba8 = rgba.into_raw();

        if rgba8.len() != expected_size {
            bail!("Decoded texture has an unexpected buffer size");
        }

        Ok(DecodedTexture {
            index: self.index,
            width,
            height,
            rgba8,
        })
    }
}

#[derive(Debug)]
pub struct ModelReport {
    pub model_name: String,
    pub model_json: PathBuf,
    pub resources: Vec<ModelResource>,
    pub textures: Vec<ModelTexture>,
}

impl ModelReport {
    pub fn missing_resources(&self) -> Vec<&ModelResource> {
        self.resources.iter().filter(|r| !r.exists).collect()
    }

    pub fn is_valid(&self) -> bool {
        self.missing_resources().is_empty()
    }

    pub fn missing_textures(&self) -> Vec<&ModelTexture> {
        self.textures.iter().filter(|t| !t.exists).collect()
    }
}

pub fn inspect_model(path: impl AsRef<Path>) -> Result<ModelReport> {
    let model_json = path.as_ref();

    let contents = std::fs::read_to_string(model_json).context("Could not read model3.json")?;

    let json: Value = serde_json::from_str(&contents).context("Invalid model3.json JSON")?;

    let references = json
        .get("FileReferences")
        .context("Missing FileReferences section")?;

    let base_dir = model_json
        .parent()
        .context("Model JSON has no parent directory")?;

    let model_name = model_json
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Unknown")
        .to_string();

    let mut resources = Vec::new();
    let mut textures = Vec::new();

    // Main Cubism model file.
    let moc = references
        .get("Moc")
        .and_then(Value::as_str)
        .context("Missing FileReferences.Moc")?;

    add_resource(&mut resources, base_dir, "MOC", moc);

    // Textures: preserve the exact array order from model3.json.
    let texture_references = references
        .get("Textures")
        .and_then(Value::as_array)
        .context("Missing or invalid FileReferences.Textures")?;

    for (index, texture) in texture_references.iter().enumerate() {
        let relative_path = texture
            .as_str()
            .with_context(|| format!("Invalid texture path at index {index}"))?;

        let full_path = base_dir.join(relative_path);
        let exists = full_path.is_file();

        textures.push(ModelTexture {
            index,
            relative_path: relative_path.to_string(),
            full_path: full_path.clone(),
            exists,
        });

        resources.push(ModelResource {
            kind: "Texture".to_string(),
            relative_path: relative_path.to_string(),
            full_path,
            exists,
        });
    }

    // Optional physics file.
    if let Some(physics) = references.get("Physics").and_then(Value::as_str) {
        add_resource(&mut resources, base_dir, "Physics", physics);
    }

    // Optional pose file.
    if let Some(pose) = references.get("Pose").and_then(Value::as_str) {
        add_resource(&mut resources, base_dir, "Pose", pose);
    }

    // Optional expressions.
    if let Some(expressions) = references.get("Expressions").and_then(Value::as_array) {
        for expression in expressions {
            if let Some(path) = expression.get("File").and_then(Value::as_str) {
                add_resource(&mut resources, base_dir, "Expression", path);
            }
        }
    }

    // Optional motion files.
    if let Some(motions) = references.get("Motions").and_then(Value::as_object) {
        for group in motions.values() {
            if let Some(motion_list) = group.as_array() {
                for motion in motion_list {
                    if let Some(path) = motion.get("File").and_then(Value::as_str) {
                        add_resource(&mut resources, base_dir, "Motion", path);
                    }
                }
            }
        }
    }

    if resources.is_empty() {
        bail!("No model resources were found");
    }

    Ok(ModelReport {
        model_name,
        model_json: model_json.to_path_buf(),
        resources,
        textures,
    })
}

fn add_resource(
    resources: &mut Vec<ModelResource>,
    base_dir: &Path,
    kind: &str,
    relative_path: &str,
) {
    let full_path = base_dir.join(relative_path);

    resources.push(ModelResource {
        kind: kind.to_string(),
        relative_path: relative_path.to_string(),
        exists: full_path.is_file(),
        full_path,
    });
}
