pub const VELOCE_NAME: &str = "VELOCE";
pub const VELOCE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn initialize() {
    tracing::info!("VELOCE core initialized");
}
