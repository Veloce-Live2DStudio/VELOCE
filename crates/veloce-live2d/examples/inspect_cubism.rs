use std::error::Error;
use veloce_live2d::CubismModel;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Usage: inspect_cubism <path-to-moc3>")?;

    println!("=== VELOCE CUBISM RUNTIME TEST ===");
    println!("Loading: {path}");

    let model = CubismModel::load(&path)?;

    println!("[OK] Cubism model loaded.");
    println!("Core version: 0x{:X}", model.core_version());
    println!("MOC version: {}", model.moc_version());
    println!("Parameters: {}", model.parameter_count()?);
    println!("Parts: {}", model.part_count()?);
    println!("Drawables: {}", model.drawable_count()?);

    println!("SUCCESS: Rust loaded the model through Cubism Core.");

    Ok(())
}
