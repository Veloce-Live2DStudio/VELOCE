use std::error::Error;
use veloce_live2d::CubismModel;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Usage: inspect_metadata <path-to-moc3>")?;

    let model = CubismModel::load(&path)?;

    println!("=== VELOCE DRAWABLE METADATA INSPECTOR ===");
    println!("Core version: {:#X}", model.core_version());
    println!("MOC version: {}", model.moc_version());
    println!("Parameters: {}", model.parameter_count()?);
    println!("Parts: {}", model.part_count()?);
    println!("Drawables: {}", model.drawable_count()?);
    println!();

    let mut total_masks = 0usize;
    let mut texture_indices = std::collections::BTreeSet::new();
    let mut additive = 0usize;
    let mut multiplicative = 0usize;
    let mut invisible = 0usize;

    for index in 0..model.drawable_count()? {
        let metadata = model.drawable_metadata(index)?;

        total_masks += metadata.masks.len();
        texture_indices.insert(metadata.texture_index);

        if metadata.constant_flags & 1 != 0 {
            additive += 1;
        }

        if metadata.constant_flags & 2 != 0 {
            multiplicative += 1;
        }

        if metadata.dynamic_flags & 1 == 0 {
            invisible += 1;
        }

        println!(
            "[{:03}] {:35} texture={} order={} blend={} part={} opacity={:.3} masks={} flags={:#04X}/{:#04X}",
            index,
            metadata.id,
            metadata.texture_index,
            metadata.draw_order,
            metadata.blend_mode,
            metadata.parent_part_index,
            metadata.opacity,
            metadata.masks.len(),
            metadata.constant_flags,
            metadata.dynamic_flags,
        );
    }

    println!();
    println!("=== METADATA SUMMARY ===");
    println!("Validated drawables: {}", model.drawable_count()?);
    println!("Texture indices: {:?}", texture_indices);
    println!("Total mask references: {}", total_masks);
    println!("Additive drawables: {}", additive);
    println!("Multiplicative drawables: {}", multiplicative);
    println!("Initially invisible drawables: {}", invisible);

    println!();
    println!("SUCCESS: Drawable metadata extracted.");

    Ok(())
}
