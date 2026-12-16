use std::error::Error;
use veloce_live2d::CubismModel;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Usage: inspect_geometry <model.moc3>")?;

    let model = CubismModel::load(path)?;
    let drawables = model.drawables()?;

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;

    for drawable in &drawables {
        for [x, y] in &drawable.geometry.positions {
            min_x = min_x.min(*x);
            max_x = max_x.max(*x);
            min_y = min_y.min(*y);
            max_y = max_y.max(*y);
        }

        for [u, v] in &drawable.geometry.uvs {
            min_u = min_u.min(*u);
            max_u = max_u.max(*u);
            min_v = min_v.min(*v);
            max_v = max_v.max(*v);
        }
    }

    println!("=== VELOCE GEOMETRY INSPECTOR ===");
    println!("Drawables: {}", drawables.len());
    println!(
        "Position bounds: X [{:.5}, {:.5}] | Y [{:.5}, {:.5}]",
        min_x, max_x, min_y, max_y
    );
    println!(
        "UV bounds: U [{:.5}, {:.5}] | V [{:.5}, {:.5}]",
        min_u, max_u, min_v, max_v
    );

    println!("\n=== FIRST 15 DRAWABLES ===");

    for drawable in drawables.iter().take(15) {
        println!(
            "#{:03} | {:20} | order={:3} | texture={} | vertices={:4} | indices={:5} | opacity={:.2} | masks={}",
            drawable.index,
            drawable.metadata.id,
            drawable.metadata.draw_order,
            drawable.metadata.texture_index,
            drawable.geometry.positions.len(),
            drawable.geometry.indices.len(),
            drawable.metadata.opacity,
            drawable.metadata.masks.len()
        );
    }

    println!("\n=== GEOMETRY INSPECTION COMPLETE ===");

    Ok(())
}
