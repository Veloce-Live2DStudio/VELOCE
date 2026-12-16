use std::env;
use veloce_model::inspect_model;

fn main() {
    let path = env::args()
        .nth(1)
        .expect("Usage: cargo run -p veloce-model --example inspect_model -- <model3.json>");

    match inspect_model(&path) {
        Ok(report) => {
            println!("\n=== VELOCE MODEL INSPECTOR ===");
            println!("Model: {}", report.model_name);
            println!("JSON:  {}", report.model_json.display());

            println!("\n--- Resources ---");

            for resource in &report.resources {
                let status = if resource.exists { "OK" } else { "MISSING" };

                println!("[{}] {}: {}", status, resource.kind, resource.relative_path);
            }

            println!("\n--- Result ---");

            if report.is_valid() {
                println!("All referenced resources were found.");
            } else {
                println!(
                    "{} resource(s) are missing.",
                    report.missing_resources().len()
                );
            }
        }

        Err(error) => {
            eprintln!("Model inspection failed: {error:#}");
            std::process::exit(1);
        }
    }
}
