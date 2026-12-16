use std::collections::BTreeSet;
use std::error::Error;

use veloce_live2d::CubismModel;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Usage: inspect_render_orders <path-to-moc3>")?;

    let model = CubismModel::load(&path)?;
    let count = model.drawable_count()?;
    let orders = model.render_orders()?;

    println!("=== VELOCE RENDER ORDER INSPECTOR ===");
    println!("Core version: {:#X}", model.core_version());
    println!("MOC version: {}", model.moc_version());
    println!("Drawables: {}", count);
    println!("Render order entries: {}", orders.len());
    println!();

    if orders.len() != count {
        return Err(format!(
            "Unexpected render order length: {} (expected {})",
            orders.len(),
            count
        ).into());
    }

    let metadata: Vec<_> = (0..count)
        .map(|index| model.drawable_metadata(index))
        .collect::<Result<_, _>>()?;

    println!("=== RAW RENDER ORDER ARRAY ===");

    for (position, value) in orders.iter().enumerate() {
        println!("[{:03}] {}", position, value);
    }

    let unique: BTreeSet<i32> = orders.iter().copied().collect();

    let is_permutation = unique.len() == count
        && orders.iter().all(|value| {
            *value >= 0 && (*value as usize) < count
        });

    println!();
    println!("=== PERMUTATION ANALYSIS ===");
    println!("Unique values: {}", unique.len());
    println!("Expected values: {}", count);
    println!("Valid permutation of 0..{}: {}", count - 1, is_permutation);

    if is_permutation {
        let mut ascending = true;
        let mut previous = None;

        println!();
        println!("=== INTERPRETATION A: ARRAY VALUES ARE DRAWABLE INDICES ===");

        for (position, value) in orders.iter().enumerate() {
            let index = *value as usize;
            let item = &metadata[index];

            if let Some(previous_order) = previous {
                if item.draw_order < previous_order {
                    ascending = false;
                }
            }

            previous = Some(item.draw_order);

            println!(
                "Render position {:03} -> Drawable {:03} | ID={:30} draw_order={}",
                position,
                index,
                item.id,
                item.draw_order
            );
        }

        println!();
        println!("Draw orders are ascending: {}", ascending);
    }

    println!();
    println!("=== INTERPRETATION B: ARRAY INDEX IS DRAWABLE INDEX ===");

    let mut rank_permutation = true;

    for (index, value) in orders.iter().enumerate() {
        if *value < 0 || (*value as usize) >= count {
            rank_permutation = false;
        }

        println!(
            "Drawable {:03} | ID={:30} draw_order={:5} render_order={:5}",
            index,
            metadata[index].id,
            metadata[index].draw_order,
            value
        );
    }

    println!();
    println!(
        "Render order values form a rank permutation: {}",
        rank_permutation && is_permutation
    );

    println!();
    println!("SUCCESS: Render order inspection completed.");

    Ok(())
}