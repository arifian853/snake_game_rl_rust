#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod env;
mod storage;
mod trainer;
mod ui;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("Snake RL")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([980.0, 660.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Snake RL",
        options,
        Box::new(|cc| Ok(Box::new(ui::SnakeRlApp::new(cc)))),
    )
}
