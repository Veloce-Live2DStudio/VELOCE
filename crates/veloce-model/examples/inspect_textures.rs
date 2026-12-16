use std::error::Error;
use veloce_model::inspect_model;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Usage: inspect_textures <path-to-model3.json>")?;

    let report = inspect_model(&path)?;

    println!("=== VELOCE TEXTURE DECODER ===");
    println!("Model: {}", report.model_name);
    println!("Textures: {}", report.textures.len());
    println!();

    let mut total_bytes = 0usize;

    for texture in &report.textures {
        let decoded = texture.decode_rgba8()?;

        total_bytes += decoded.rgba8.len();

        println!("[OK] Texture {}: {}", decoded.index, texture.relative_path);

        println!("     Dimensions: {}x{}", decoded.width, decoded.height);

        println!("     RGBA bytes: {}", decoded.rgba8.len());

        println!();
    }

    println!("=== SUMMARY ===");
    println!("Decoded textures: {}", report.textures.len());
    println!("Total RGBA memory: {} bytes", total_bytes);

    println!();
    println!("SUCCESS: All textures decoded.");

    Ok(())
}
