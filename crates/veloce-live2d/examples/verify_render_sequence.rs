use std::error::Error;
use veloce_live2d::CubismModel;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Usage: verify_render_sequence <path-to-moc3>")?;

    let model = CubismModel::load(&path)?;
    let drawables = model.drawables()?;
    let ranks = model.render_orders()?;

    println!("=== VELOCE RENDER SEQUENCE VALIDATION ===");
    println!("Drawables: {}", drawables.len());

    let mut valid = true;

    for (position, drawable) in drawables.iter().enumerate() {
        let rank = ranks[drawable.index];

        if rank as usize != position {
            valid = false;
        }

        println!(
            "[{:03}] rank={:03} index={:03} id={}",
            position,
            rank,
            drawable.index,
            drawable.metadata.id
        );
    }

    println!();
    println!("Render sequence valid: {}", valid);

    if !valid {
        return Err("Render sequence validation failed".into());
    }

    println!("SUCCESS: All drawables are in Cubism render order.");

    Ok(())
}