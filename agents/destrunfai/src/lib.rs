mod belief;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
#[cfg(not(target_arch = "wasm32"))]
mod datagen;
mod dds;
mod nn;
mod search;
#[cfg(target_arch = "wasm32")]
mod wasm;
