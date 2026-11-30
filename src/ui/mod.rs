pub mod board;
pub mod charts;
pub mod icons;
pub mod neural_viz;
pub mod shader;
pub mod theme;

use crate::agent::AgentKind;
use crate::env::{Direction, ScenarioKind};
use crate::storage::ModelEntry;
use crate::trainer::{AppMode, SimulationEngine, SpeedPreset};
use eframe::egui::{self, Color32, CornerRadius, Key, Margin, Stroke, StrokeKind, Vec2};
use icons::{icon_capsule_button, icon_circle_button, IconKind};
use std::path::PathBuf;
use std::time::Instant;
use theme::{
    apply_editorial_theme, capsule_button, install_native_fonts, liquid_glass_box, primary_capsule,
    quiet_button, Palette, ThemeMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Screen {
    Home,
    Setup { target_mode: AppMode },
    Arena,
    Models { from_arena: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    Brain,
    Progress,
    Tune,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrainSetupTab {
    NewModel,
    RetrainExisting,
}

struct HudAnimator {
    display_score: u32,
    display_best: u32,
    display_ep: f64,
    display_avg: f32,
    score_pulse: f32,
    best_pulse: f32,
    ep_pulse: f32,
    turbo_sample_timer: f32,
}

impl HudAnimator {
    fn new() -> Self {
        Self {
            display_score: 0,
            display_best: 0,
            display_ep: 0.0,
            display_avg: 0.0,
            score_pulse: 0.0,
            best_pulse: 0.0,
            ep_pulse: 0.0,
            turbo_sample_timer: 0.0,
        }
    }

    fn snap_to(&mut self, sim: &SimulationEngine) {
        self.display_score = sim.env.score;
        self.display_best = match sim.mode {
            AppMode::WatchBot => sim.eval_best_score,
            _ => sim.best_score,
        };
        self.display_ep = sim.episodes as f64;
        self.display_avg = match sim.mode {
            AppMode::WatchBot => sim.eval_average(),
            _ => sim.rolling_average(),
        };
        self.score_pulse = 0.0;
        self.best_pulse = 0.0;
        self.ep_pulse = 0.0;
        self.turbo_sample_timer = 0.0;
    }

    fn update(&mut self, sim: &SimulationEngine, dt: f32) {
        let dt = dt.clamp(0.001, 0.08);
        self.score_pulse = (self.score_pulse - dt * 2.2).max(0.0);
        self.best_pulse = (self.best_pulse - dt * 1.4).max(0.0);
        self.ep_pulse = (self.ep_pulse - dt * 2.5).max(0.0);

        let target_best = match sim.mode {
            AppMode::WatchBot => sim.eval_best_score,
            _ => sim.best_score,
        };
        if target_best > self.display_best {
            self.display_best = target_best;
            self.best_pulse = 1.0;
        } else if target_best < self.display_best {
            self.display_best = target_best;
        }

        // Smooth odometer interpolation for Episode & Rolling Avg (eliminates 60Hz jitter!)
        let target_ep = sim.episodes as f64;
        let ep_diff = target_ep - self.display_ep;
        if ep_diff.abs() < 0.6 {
            self.display_ep = target_ep;
        } else if ep_diff > 0.0 {
            let alpha = (1.0 - (-dt as f64 * 14.0).exp()).clamp(0.05, 1.0);
            self.display_ep += ep_diff * alpha;
            self.ep_pulse = (self.ep_pulse + dt * 4.0).min(0.65);
        } else {
            self.display_ep = target_ep;
        }

        let target_avg = match sim.mode {
            AppMode::WatchBot => sim.eval_average(),
            _ => sim.rolling_average(),
        };
        let avg_alpha = (1.0 - (-dt * 8.0).exp()).clamp(0.05, 1.0);
        self.display_avg += (target_avg - self.display_avg) * avg_alpha;

        // Score: instant when slow/normal/manual, gently throttled (~7 Hz) in Turbo so digits stay readable!
        let is_fast_train = sim.mode == AppMode::Train
            && sim.running
            && matches!(sim.speed, SpeedPreset::Fast | SpeedPreset::Turbo);
        if is_fast_train {
            self.turbo_sample_timer += dt;
            if self.turbo_sample_timer >= 0.14 {
                self.turbo_sample_timer = 0.0;
                // Show most recent completed episode score in Turbo so it never flashes 0-1-2 mid-flight
                let sampled = sim
                    .history
                    .back()
                    .map(|p| p.score)
                    .unwrap_or(sim.env.score);
                if sampled > self.display_score {
                    self.score_pulse = 0.85;
                }
                self.display_score = sampled;
            }
        } else {
            if sim.env.score > self.display_score {
                self.score_pulse = 1.0;
            }
            self.display_score = sim.env.score;
            self.turbo_sample_timer = 0.0;
        }
    }
}

pub struct SnakeRlApp {
    pub sim: SimulationEngine,
    pub demo_sim: SimulationEngine,
    screen: Screen,
    theme_mode: ThemeMode,
    inspector_open: bool,
    inspector_tab: InspectorTab,

    draft_scenario: ScenarioKind,
    draft_agent: AgentKind,
    draft_model_name: String,
    draft_name_edited: bool,
    train_setup_tab: TrainSetupTab,
    selected_retrain_path: Option<PathBuf>,

    manual_use_advisor: bool,
    selected_advisor_path: Option<PathBuf>,

    // Models CRUD UI state
    show_save_as: bool,
    save_as_input: String,
    renaming_path: Option<PathBuf>,
    rename_input: String,
    confirm_delete_path: Option<PathBuf>,

    hud: HudAnimator,

    start_time: Instant,
    last_frame: Instant,
}

impl SnakeRlApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_native_fonts(&cc.egui_ctx);
        let theme_mode = ThemeMode::Light; // Default: Calm Warm Beige
        let pal = Palette::for_mode(theme_mode);
        apply_editorial_theme(&cc.egui_ctx, &pal);
        shader::init_backdrop_resources(cc);

        let mut demo_sim = SimulationEngine::new(ScenarioKind::Classic, AgentKind::DoubleQ);
        demo_sim.agent.params_mut().epsilon_decay = 0.98;
        demo_sim.train_burst(180);
        demo_sim.set_mode(AppMode::WatchBot);
        demo_sim.speed = SpeedPreset::Slow;
        demo_sim.show_sensors = false;

        let sim = SimulationEngine::new(ScenarioKind::Classic, AgentKind::DoubleDqn);
        let draft_model_name =
            SimulationEngine::default_model_name(ScenarioKind::Classic, AgentKind::DoubleDqn);
        let first_model_path = sim.saved_models.first().map(|m| m.path.clone());

        Self {
            sim,
            demo_sim,
            screen: Screen::Home,
            theme_mode,
            inspector_open: true,
            inspector_tab: InspectorTab::Brain,
            draft_scenario: ScenarioKind::Classic,
            draft_agent: AgentKind::DoubleDqn,
            draft_model_name,
            draft_name_edited: false,
            train_setup_tab: TrainSetupTab::NewModel,
            selected_retrain_path: first_model_path.clone(),
            manual_use_advisor: false,
            selected_advisor_path: first_model_path,
            show_save_as: false,
            save_as_input: String::new(),
            renaming_path: None,
            rename_input: String::new(),
            confirm_delete_path: None,
            hud: HudAnimator::new(),
            start_time: Instant::now(),
            last_frame: Instant::now(),
        }
    }

    fn toggle_theme(&mut self, ctx: &egui::Context) {
        self.theme_mode = self.theme_mode.toggle();
        let pal = Palette::for_mode(self.theme_mode);
        apply_editorial_theme(ctx, &pal);
    }

    fn theme_icon(&self) -> (IconKind, &'static str) {
        if self.theme_mode == ThemeMode::Dark {
            (IconKind::Sun, "Beralih ke Mode Terang")
        } else {
            (IconKind::Moon, "Beralih ke Mode Gelap")
        }
    }

    fn open_setup(&mut self, target_mode: AppMode) {
        self.sim.refresh_models();
        self.draft_scenario = self.sim.env.scenario;
        self.draft_agent = self.sim.agent.kind();
        self.draft_model_name =
            SimulationEngine::default_model_name(self.draft_scenario, self.draft_agent);
        self.draft_name_edited = false;
        self.train_setup_tab = TrainSetupTab::NewModel;

        if self.selected_retrain_path.is_none()
            || !self
                .sim
                .saved_models
                .iter()
                .any(|m| Some(&m.path) == self.selected_retrain_path.as_ref())
        {
            self.selected_retrain_path = self.sim.saved_models.first().map(|m| m.path.clone());
        }
        if self.selected_advisor_path.is_none()
            || !self
                .sim
                .saved_models
                .iter()
                .any(|m| Some(&m.path) == self.selected_advisor_path.as_ref())
        {
            self.selected_advisor_path = self
                .sim
                .saved_models
                .iter()
                .find(|m| m.scenario == self.draft_scenario)
                .or_else(|| self.sim.saved_models.first())
                .map(|m| m.path.clone());
        }
        if self.sim.saved_models.is_empty() {
            self.manual_use_advisor = false;
        }
        self.screen = Screen::Setup { target_mode };
    }

    fn open_models(&mut self, from_arena: bool) {
        self.sim.refresh_models();
        self.show_save_as = false;
        self.save_as_input =
            SimulationEngine::default_model_name(self.sim.env.scenario, self.sim.agent.kind());
        self.renaming_path = None;
        self.rename_input.clear();
        self.confirm_delete_path = None;
        self.screen = Screen::Models { from_arena };
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context) {
        if !matches!(self.screen, Screen::Arena) {
            return;
        }
        ctx.input(|i| {
            if i.key_pressed(Key::Space) {
                if !self.sim.started {
                    self.sim.start_session();
                } else if self.sim.mode == AppMode::Manual && self.sim.env.game_over {
                    self.sim.current_obs = self.sim.env.reset();
                    self.sim.running = true;
                } else {
                    self.sim.running = !self.sim.running;
                }
            }
            if i.key_pressed(Key::R) {
                self.sim.current_obs = self.sim.env.reset();
                self.sim.started = true;
                self.sim.running = true;
            }
            if i.key_pressed(Key::N) && self.sim.mode != AppMode::Manual {
                self.sim.started = true;
                self.sim.running = false;
                self.sim.step_once();
                self.sim.last_neural = self.sim.agent.neural_snapshot(&self.sim.current_obs);
            }

            if self.sim.mode == AppMode::Manual {
                let mut moved = false;
                if i.key_pressed(Key::ArrowUp) || i.key_pressed(Key::W) {
                    self.sim.queue_manual_direction(Direction::Up);
                    moved = true;
                }
                if i.key_pressed(Key::ArrowDown) || i.key_pressed(Key::S) {
                    self.sim.queue_manual_direction(Direction::Down);
                    moved = true;
                }
                if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::A) {
                    self.sim.queue_manual_direction(Direction::Left);
                    moved = true;
                }
                if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::D) {
                    self.sim.queue_manual_direction(Direction::Right);
                    moved = true;
                }
                if moved && !self.sim.started {
                    self.sim.start_session();
                }
            }
        });
    }

    fn draw_home(&mut self, ctx: &egui::Context, screen_rect: egui::Rect, time: f32, pal: &Palette) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                board::draw_snake_board(ui, &self.demo_sim, pal, time, true);
            });

        // Clean top-right circular Liquid Glass theme icon (never overflows!)
        egui::Area::new(egui::Id::new("home_theme_toggle"))
            .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-22.0, 20.0))
            .show(ctx, |ui| {
                let (icon, tip) = self.theme_icon();
                let lbl = if pal.is_dark { "Terang" } else { "Gelap" };
                liquid_glass_box(
                    ui,
                    screen_rect,
                    20.0,
                    Margin::same(6),
                    time,
                    pal,
                    0.60,
                    |ui| {
                        if icon_capsule_button(ui, icon, lbl, false, pal) {
                            self.toggle_theme(ctx);
                        }
                    },
                )
                .response
                .on_hover_text(tip);
            });

        // Centered Main Menu
        egui::Area::new(egui::Id::new("home_menu_center"))
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.label(
                        egui::RichText::new("Snake RL")
                            .size(40.0)
                            .strong()
                            .color(pal.ink_primary),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("Belajar Reinforcement Learning secara visual dan tenang.")
                            .size(14.5)
                            .color(pal.ink_secondary),
                    );
                    ui.add_space(28.0);

                    // 3 equal-height Liquid Glass cards with bottom-aligned CTA buttons
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 18.0;

                        self.menu_card(
                            ui,
                            screen_rect,
                            time,
                            pal,
                            "Main Manual",
                            "Bermain Snake klasik secara langsung, dengan opsi petunjuk langkah dari model terlatih.",
                            "Mulai Main",
                            pal.ochre,
                            |app| {
                                app.open_setup(AppMode::Manual);
                            },
                        );

                        self.menu_card(
                            ui,
                            screen_rect,
                            time,
                            pal,
                            "Latih Agen",
                            "Buat model baru atau retrain model lama, lalu amati bagaimana agen belajar.",
                            "Pilih Skenario",
                            pal.sage,
                            |app| {
                                app.open_setup(AppMode::Train);
                            },
                        );

                        self.menu_card(
                            ui,
                            screen_rect,
                            time,
                            pal,
                            "Model & Bot",
                            "Muat model yang sudah kamu simpan untuk menonton bot bermain atau lanjut latihan.",
                            "Buka Pustaka",
                            pal.slate_blue,
                            |app| {
                                app.open_models(false);
                            },
                        );
                    });

                    ui.add_space(22.0);
                    let count = self.sim.saved_models.len();
                    let note = if count == 0 {
                        "Tip: mulai dari Latih Agen untuk melatih & menyimpan model pertamamu.".to_string()
                    } else {
                        format!("{count} model tersimpan siap dijalankan.")
                    };
                    ui.label(egui::RichText::new(note).size(12.0).color(pal.ink_muted));
                });
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn menu_card(
        &mut self,
        ui: &mut egui::Ui,
        screen_rect: egui::Rect,
        time: f32,
        pal: &Palette,
        title: &str,
        desc: &str,
        cta: &str,
        accent: Color32,
        on_click: impl FnOnce(&mut Self),
    ) {
        let mut clicked = false;
        let card_w = 216.0;
        let card_h = 186.0;

        liquid_glass_box(
            ui,
            screen_rect,
            24.0,
            Margin::same(22),
            time,
            pal,
            0.64,
            |ui| {
                // Allocate EXACT identical card box so all 3 cards & CTA buttons align to the exact pixel!
                let (card_rect, _) =
                    ui.allocate_exact_size(Vec2::new(card_w, card_h), egui::Sense::hover());

                let top_rect = egui::Rect::from_min_max(
                    card_rect.min,
                    egui::pos2(card_rect.max.x, card_rect.max.y - 44.0),
                );
                let mut top_ui = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(top_rect)
                        .layout(egui::Layout::top_down(egui::Align::LEFT)),
                );
                top_ui.set_clip_rect(top_rect);
                let (dot_r, _) =
                    top_ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                top_ui.painter().circle_filled(dot_r.center(), 4.5, accent);
                top_ui.add_space(10.0);
                top_ui.label(
                    egui::RichText::new(title)
                        .size(18.0)
                        .strong()
                        .color(pal.ink_primary),
                );
                top_ui.add_space(6.0);
                top_ui.label(
                    egui::RichText::new(desc)
                        .size(12.5)
                        .color(pal.ink_secondary),
                );

                // Pinned bottom CTA button using exact bottom coordinates
                let btn_rect = egui::Rect::from_min_max(
                    egui::pos2(card_rect.min.x, card_rect.max.y - 36.0),
                    card_rect.max,
                );
                let resp = ui.interact(
                    btn_rect,
                    ui.make_persistent_id(title),
                    egui::Sense::click(),
                );
                let fill = if resp.hovered() {
                    Color32::from_rgb(
                        accent.r().saturating_add(12),
                        accent.g().saturating_add(12),
                        accent.b().saturating_add(12),
                    )
                } else {
                    accent
                };
                let painter = ui.painter();
                painter.rect_filled(btn_rect, CornerRadius::same(14), fill);
                let fg = Color32::from_rgb(252, 250, 246);
                let galley = painter.layout_no_wrap(
                    cta.to_string(),
                    egui::FontId::proportional(13.0),
                    fg,
                );
                painter.galley(
                    egui::pos2(
                        btn_rect.center().x - galley.size().x * 0.5,
                        btn_rect.center().y - galley.size().y * 0.5,
                    ),
                    galley,
                    fg,
                );
                if resp.clicked() {
                    clicked = true;
                }
            },
        );
        if clicked {
            on_click(self);
        }
    }

    fn draw_setup(
        &mut self,
        ctx: &egui::Context,
        screen_rect: egui::Rect,
        time: f32,
        pal: &Palette,
        target_mode: AppMode,
    ) {
        let content_w = 620.0;
        let gap = 12.0;

        egui::Area::new(egui::Id::new("setup_sheet"))
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                liquid_glass_box(
                    ui,
                    screen_rect,
                    26.0,
                    Margin::same(26),
                    time,
                    pal,
                    0.70,
                    |ui| {
                        ui.set_width(content_w);

                        // Balanced Header: Circular Back Arrow + Title + Circular Theme Icon
                        ui.allocate_ui_with_layout(
                            Vec2::new(content_w, 34.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                if icon_circle_button(
                                    ui,
                                    IconKind::BackArrow,
                                    32.0,
                                    false,
                                    pal,
                                    "Kembali ke Menu",
                                ) {
                                    self.screen = Screen::Home;
                                }
                                ui.add_space(6.0);
                                let heading = match target_mode {
                                    AppMode::Manual => "Siapkan Permainan",
                                    AppMode::Train => "Siapkan Sesi Latihan",
                                    AppMode::WatchBot => "Siapkan Arena Bot",
                                };
                                ui.label(
                                    egui::RichText::new(heading)
                                        .size(20.0)
                                        .strong()
                                        .color(pal.ink_primary),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let (icon, tip) = self.theme_icon();
                                        if icon_circle_button(ui, icon, 32.0, false, pal, tip) {
                                            self.toggle_theme(ctx);
                                        }
                                    },
                                );
                            },
                        );

                        ui.add_space(16.0);

                        if target_mode == AppMode::Train {
                            // Clear choice right at the top: Create New Model vs Retrain Existing Model
                            ui.horizontal(|ui| {
                                if capsule_button(
                                    ui,
                                    "Buat Model Baru",
                                    self.train_setup_tab == TrainSetupTab::NewModel,
                                    pal,
                                ) {
                                    self.train_setup_tab = TrainSetupTab::NewModel;
                                }
                                let retrain_lbl = format!(
                                    "Retrain Model Lama ({})",
                                    self.sim.saved_models.len()
                                );
                                if capsule_button(
                                    ui,
                                    &retrain_lbl,
                                    self.train_setup_tab == TrainSetupTab::RetrainExisting,
                                    pal,
                                ) {
                                    self.sim.refresh_models();
                                    self.train_setup_tab = TrainSetupTab::RetrainExisting;
                                }
                            });
                            ui.add_space(16.0);
                        }

                        if target_mode == AppMode::Train
                            && self.train_setup_tab == TrainSetupTab::RetrainExisting
                        {
                            // RETRAIN EXISTING MODEL PICKER
                            ui.label(
                                egui::RichText::new("Pilih Model yang Ingin Dilatih Ulang")
                                    .size(13.5)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new(
                                    "Progres latihan lanjutan akan disimpan ke model yang sama agar file tidak menumpuk.",
                                )
                                .size(11.5)
                                .color(pal.ink_secondary),
                            );
                            ui.add_space(10.0);

                            if self.sim.saved_models.is_empty() {
                                full_width_inset_card(ui, content_w, pal, |ui, _| {
                                    ui.vertical_centered(|ui| {
                                        ui.add_space(10.0);
                                        ui.label(
                                            egui::RichText::new("Belum ada model tersimpan untuk dilatih ulang.")
                                                .size(13.0)
                                                .color(pal.ink_secondary),
                                        );
                                        ui.add_space(10.0);
                                        if capsule_button(ui, "Buat Model Baru", true, pal) {
                                            self.train_setup_tab = TrainSetupTab::NewModel;
                                        }
                                        ui.add_space(6.0);
                                    });
                                });
                            } else {
                                let models = self.sim.saved_models.clone();
                                draw_model_picker_list(
                                    ui,
                                    content_w,
                                    260.0,
                                    &models,
                                    &mut self.selected_retrain_path,
                                    None,
                                    pal,
                                );
                            }

                            ui.add_space(20.0);
                            ui.allocate_ui_with_layout(
                                Vec2::new(content_w, 36.0),
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if let Some(path) = self.selected_retrain_path.clone() {
                                        if primary_capsule(ui, "Lanjutkan Latihan →", pal)
                                            && self.sim.load_model_from_path(&path, AppMode::Train)
                                        {
                                            self.hud.snap_to(&self.sim);
                                            self.inspector_open = true;
                                            self.inspector_tab = InspectorTab::Brain;
                                            self.screen = Screen::Arena;
                                        }
                                    }
                                },
                            );
                        } else if target_mode == AppMode::Train {
                            // CREATE NEW MODEL FLOW
                            // 1. Model Name first so it has an identity from the start
                            ui.label(
                                egui::RichText::new("1. Nama Model Baru")
                                    .size(13.5)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.add_space(6.0);
                            let name_resp = ui.add_sized(
                                Vec2::new(content_w, 34.0),
                                egui::TextEdit::singleline(&mut self.draft_model_name)
                                    .hint_text("Contoh: dqn-classic-percobaan-1")
                                    .vertical_align(egui::Align::Center),
                            );
                            if name_resp.changed() {
                                self.draft_name_edited = true;
                            }

                            ui.add_space(16.0);

                            // 2. Scenario Picker (2x2 exact)
                            ui.label(
                                egui::RichText::new("2. Pilih Skenario Arena")
                                    .size(13.5)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.add_space(8.0);
                            if draw_scenario_grid(ui, content_w, gap, &mut self.draft_scenario, pal)
                                && !self.draft_name_edited
                            {
                                self.draft_model_name = SimulationEngine::default_model_name(
                                    self.draft_scenario,
                                    self.draft_agent,
                                );
                            }

                            ui.add_space(16.0);

                            // 3. Agent Selection (3 equal cards)
                            ui.label(
                                egui::RichText::new("3. Pilih Metode Belajar Agen")
                                    .size(13.5)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.add_space(8.0);
                            let agent_w = (content_w - gap * 2.0) / 3.0;
                            let agent_h = 104.0;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for kind in AgentKind::ALL {
                                    let selected = self.draft_agent == kind;
                                    if fixed_option_card(
                                        ui,
                                        Vec2::new(agent_w, agent_h),
                                        selected,
                                        pal,
                                        |ui| {
                                            ui.vertical(|ui| {
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        egui::RichText::new(kind.title())
                                                            .size(14.0)
                                                            .strong()
                                                            .color(pal.ink_primary),
                                                    );
                                                    ui.with_layout(
                                                        egui::Layout::right_to_left(
                                                            egui::Align::Center,
                                                        ),
                                                        |ui| {
                                                            ui.label(
                                                                egui::RichText::new(kind.badge())
                                                                    .size(10.5)
                                                                    .color(pal.sage),
                                                            );
                                                        },
                                                    );
                                                });
                                                ui.add_space(5.0);
                                                ui.label(
                                                    egui::RichText::new(kind.summary())
                                                        .size(11.5)
                                                        .color(pal.ink_secondary),
                                                );
                                            });
                                        },
                                    ) {
                                        self.draft_agent = kind;
                                        if !self.draft_name_edited {
                                            self.draft_model_name =
                                                SimulationEngine::default_model_name(
                                                    self.draft_scenario,
                                                    self.draft_agent,
                                                );
                                        }
                                    }
                                }
                            });

                            ui.add_space(20.0);

                            // Footer
                            ui.allocate_ui_with_layout(
                                Vec2::new(content_w, 36.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    if !self.sim.saved_models.is_empty()
                                        && capsule_button(ui, "Kelola Pustaka Model", false, pal)
                                    {
                                        self.open_models(false);
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if primary_capsule(ui, "Mulai Latihan →", pal) {
                                                let name = self.draft_model_name.clone();
                                                self.sim.configure_new_training(
                                                    &name,
                                                    self.draft_scenario,
                                                    self.draft_agent,
                                                );
                                                self.hud.snap_to(&self.sim);
                                                self.inspector_open = true;
                                                self.inspector_tab = InspectorTab::Brain;
                                                self.screen = Screen::Arena;
                                            }
                                        },
                                    );
                                },
                            );
                        } else {
                            // MANUAL PLAY SETUP WITH REAL TRAINED MODEL PICKER FOR AI HINT
                            ui.label(
                                egui::RichText::new("1. Pilih Skenario Arena")
                                    .size(13.5)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.add_space(8.0);
                            draw_scenario_grid(ui, content_w, gap, &mut self.draft_scenario, pal);

                            ui.add_space(18.0);

                            ui.label(
                                egui::RichText::new("2. Saran Langkah AI (Opsional)")
                                    .size(13.5)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                if capsule_button(
                                    ui,
                                    "Tanpa Saran AI",
                                    !self.manual_use_advisor,
                                    pal,
                                ) {
                                    self.manual_use_advisor = false;
                                }
                                let advisor_lbl = format!(
                                    "Pakai Model Tersimpan ({})",
                                    self.sim.saved_models.len()
                                );
                                if capsule_button(
                                    ui,
                                    &advisor_lbl,
                                    self.manual_use_advisor,
                                    pal,
                                ) {
                                    self.sim.refresh_models();
                                    self.manual_use_advisor = true;
                                }
                            });

                            if self.manual_use_advisor {
                                ui.add_space(10.0);
                                if self.sim.saved_models.is_empty() {
                                    full_width_inset_card(ui, content_w, pal, |ui, _| {
                                        ui.label(
                                            egui::RichText::new(
                                                "Belum ada model terlatih tersimpan. Latih & simpan model terlebih dahulu agar bisa digunakan sebagai Saran AI.",
                                            )
                                            .size(12.0)
                                            .color(pal.ink_secondary),
                                        );
                                    });
                                } else {
                                    let models = self.sim.saved_models.clone();
                                    draw_model_picker_list(
                                        ui,
                                        content_w,
                                        155.0,
                                        &models,
                                        &mut self.selected_advisor_path,
                                        Some(self.draft_scenario),
                                        pal,
                                    );
                                }
                            }

                            ui.add_space(20.0);

                            ui.allocate_ui_with_layout(
                                Vec2::new(content_w, 36.0),
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if primary_capsule(ui, "Mulai Main →", pal) {
                                        let advisor = if self.manual_use_advisor {
                                            self.selected_advisor_path.clone()
                                        } else {
                                            None
                                        };
                                        self.sim.configure_manual(
                                            self.draft_scenario,
                                            advisor.as_deref(),
                                        );
                                        self.hud.snap_to(&self.sim);
                                        self.inspector_open = false;
                                        self.screen = Screen::Arena;
                                    }
                                },
                            );
                        }
                    },
                );
            });
    }

    fn draw_models_screen(
        &mut self,
        ctx: &egui::Context,
        screen_rect: egui::Rect,
        time: f32,
        pal: &Palette,
        from_arena: bool,
    ) {
        let content_w = 640.0;

        egui::Area::new(egui::Id::new("models_sheet"))
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                liquid_glass_box(
                    ui,
                    screen_rect,
                    26.0,
                    Margin::same(26),
                    time,
                    pal,
                    0.70,
                    |ui| {
                        ui.set_width(content_w);

                        // Balanced Header with Circular Back Arrow & Theme Icon
                        ui.allocate_ui_with_layout(
                            Vec2::new(content_w, 34.0),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                if icon_circle_button(
                                    ui,
                                    IconKind::BackArrow,
                                    32.0,
                                    false,
                                    pal,
                                    "Kembali",
                                ) {
                                    self.screen = if from_arena {
                                        Screen::Arena
                                    } else {
                                        Screen::Home
                                    };
                                }
                                ui.add_space(6.0);
                                ui.label(
                                    egui::RichText::new("Pustaka Model")
                                        .size(20.0)
                                        .strong()
                                        .color(pal.ink_primary),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let (icon, tip) = self.theme_icon();
                                        if icon_circle_button(ui, icon, 32.0, false, pal, tip) {
                                            self.toggle_theme(ctx);
                                        }
                                    },
                                );
                            },
                        );

                        // Active Model Card: In-place Update + Save As New (prevents file clutter!)
                        if from_arena || self.sim.episodes > 0 {
                            ui.add_space(16.0);
                            full_width_inset_card(ui, content_w, pal, |ui, inner_w| {
                                ui.allocate_ui_with_layout(
                                    Vec2::new(inner_w, 38.0),
                                    egui::Layout::left_to_right(egui::Align::Center),
                                    |ui| {
                                        ui.vertical(|ui| {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Aktif: {}",
                                                    self.sim.suggested_model_name()
                                                ))
                                                .size(14.0)
                                                .strong()
                                                .color(pal.ink_primary),
                                            );
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{} · {} · {} episode · Best skor {}",
                                                    self.sim.agent.kind().title(),
                                                    self.sim.env.scenario.title(),
                                                    self.sim.episodes,
                                                    self.sim.best_score
                                                ))
                                                .size(11.5)
                                                .color(pal.ink_secondary),
                                            );
                                        });
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if primary_capsule(ui, "Simpan", pal) {
                                                    self.sim.save_active_model();
                                                }
                                                if capsule_button(
                                                    ui,
                                                    "Simpan Baru",
                                                    self.show_save_as,
                                                    pal,
                                                ) {
                                                    self.show_save_as = !self.show_save_as;
                                                    if self.show_save_as {
                                                        self.save_as_input =
                                                            SimulationEngine::default_model_name(
                                                                self.sim.env.scenario,
                                                                self.sim.agent.kind(),
                                                            );
                                                    }
                                                }
                                            },
                                        );
                                    },
                                );

                                if self.show_save_as {
                                    ui.add_space(10.0);
                                    ui.horizontal(|ui| {
                                        let input_w = (inner_w - 134.0).max(200.0);
                                        ui.add_sized(
                                            Vec2::new(input_w, 32.0),
                                            egui::TextEdit::singleline(&mut self.save_as_input)
                                                .hint_text("Nama model baru...")
                                                .vertical_align(egui::Align::Center),
                                        );
                                        if capsule_button(ui, "Buat Salinan", true, pal) {
                                            let name = self.save_as_input.clone();
                                            self.sim.save_as_new_model(&name);
                                            self.show_save_as = false;
                                        }
                                    });
                                }
                            });
                        }

                        ui.add_space(18.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Model Tersimpan ({})",
                                    self.sim.saved_models.len()
                                ))
                                .size(13.5)
                                .strong()
                                .color(pal.ink_primary),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if capsule_button(ui, "+ Latih Model Baru", false, pal) {
                                    self.open_setup(AppMode::Train);
                                }
                            });
                        });
                        ui.add_space(8.0);

                        if self.sim.saved_models.is_empty() {
                            full_width_inset_card(ui, content_w, pal, |ui, _| {
                                ui.vertical_centered(|ui| {
                                    ui.add_space(8.0);
                                    ui.label(
                                        egui::RichText::new("Belum ada model tersimpan.")
                                            .size(13.5)
                                            .color(pal.ink_secondary),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        egui::RichText::new("Buat & latih model pertamamu untuk ditonton atau dipakai sebagai Saran AI.")
                                            .size(12.0)
                                            .color(pal.ink_muted),
                                    );
                                    ui.add_space(12.0);
                                    if primary_capsule(ui, "Buat Model Baru", pal) {
                                        self.open_setup(AppMode::Train);
                                    }
                                    ui.add_space(4.0);
                                });
                            });
                        } else {
                            let entries = self.sim.saved_models.clone();
                            let mut watch_path: Option<PathBuf> = None;
                            let mut retrain_path: Option<PathBuf> = None;
                            let mut do_rename: Option<(PathBuf, String)> = None;
                            let mut do_delete: Option<PathBuf> = None;

                            egui::ScrollArea::vertical()
                                .max_height(310.0)
                                .show(ui, |ui| {
                                    ui.set_width(content_w);
                                    ui.spacing_mut().item_spacing.y = 8.0;

                                    for entry in &entries {
                                        let is_renaming =
                                            self.renaming_path.as_ref() == Some(&entry.path);
                                        let is_confirm_del =
                                            self.confirm_delete_path.as_ref() == Some(&entry.path);

                                        full_width_inset_card(ui, content_w, pal, |ui, inner_w| {
                                            if is_renaming {
                                                ui.horizontal(|ui| {
                                                    let input_w = (inner_w - 156.0).max(180.0);
                                                    ui.add_sized(
                                                        Vec2::new(input_w, 30.0),
                                                        egui::TextEdit::singleline(
                                                            &mut self.rename_input,
                                                        )
                                                        .vertical_align(egui::Align::Center),
                                                    );
                                                    if capsule_button(ui, "Simpan", true, pal) {
                                                        do_rename = Some((
                                                            entry.path.clone(),
                                                            self.rename_input.clone(),
                                                        ));
                                                    }
                                                    if quiet_button(ui, "Batal", pal) {
                                                        self.renaming_path = None;
                                                    }
                                                });
                                            } else {
                                                ui.allocate_ui_with_layout(
                                                    Vec2::new(inner_w, 38.0),
                                                    egui::Layout::left_to_right(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        ui.vertical(|ui| {
                                                            ui.label(
                                                                egui::RichText::new(&entry.name)
                                                                    .size(14.0)
                                                                    .strong()
                                                                    .color(pal.ink_primary),
                                                            );
                                                            ui.label(
                                                                egui::RichText::new(format!(
                                                                    "{} · {} · {} ep · Best {}",
                                                                    entry.agent_kind.title(),
                                                                    entry.scenario.title(),
                                                                    entry.episodes_trained,
                                                                    entry.best_score
                                                                ))
                                                                .size(11.5)
                                                                .color(pal.ink_secondary),
                                                            );
                                                        });

                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if is_confirm_del {
                                                                    if quiet_button(ui, "Batal", pal) {
                                                                        self.confirm_delete_path = None;
                                                                    }
                                                                    if danger_capsule(ui, "Yakin Hapus", pal) {
                                                                        do_delete = Some(entry.path.clone());
                                                                        self.confirm_delete_path = None;
                                                                    }
                                                                } else {
                                                                    if quiet_button(ui, "Hapus", pal) {
                                                                        self.confirm_delete_path =
                                                                            Some(entry.path.clone());
                                                                        self.renaming_path = None;
                                                                    }
                                                                    if quiet_button(ui, "Ubah Nama", pal) {
                                                                        self.renaming_path =
                                                                            Some(entry.path.clone());
                                                                        self.rename_input =
                                                                            entry.name.clone();
                                                                        self.confirm_delete_path = None;
                                                                    }
                                                                    if capsule_button(
                                                                        ui,
                                                                        "Retrain",
                                                                        false,
                                                                        pal,
                                                                    ) {
                                                                        retrain_path =
                                                                            Some(entry.path.clone());
                                                                    }
                                                                    if capsule_button(
                                                                        ui,
                                                                        "Tonton",
                                                                        true,
                                                                        pal,
                                                                    ) {
                                                                        watch_path =
                                                                            Some(entry.path.clone());
                                                                    }
                                                                }
                                                            },
                                                        );
                                                    },
                                                );
                                            }
                                        });
                                    }
                                });

                            if let Some(p) = watch_path {
                                if self.sim.load_model_from_path(&p, AppMode::WatchBot) {
                                    self.hud.snap_to(&self.sim);
                                    self.inspector_open = false;
                                    self.screen = Screen::Arena;
                                }
                            } else if let Some(p) = retrain_path {
                                if self.sim.load_model_from_path(&p, AppMode::Train) {
                                    self.hud.snap_to(&self.sim);
                                    self.inspector_open = true;
                                    self.screen = Screen::Arena;
                                }
                            } else if let Some((p, new_name)) = do_rename {
                                if self.sim.rename_model_path(&p, &new_name) {
                                    self.renaming_path = None;
                                }
                            } else if let Some(p) = do_delete {
                                self.sim.delete_model_path(&p);
                            }
                        }

                        if let Some((msg, ts)) = &self.sim.status_message {
                            if ts.elapsed().as_secs_f32() < 5.0 {
                                ui.add_space(10.0);
                                ui.label(egui::RichText::new(msg).size(12.0).color(pal.sage));
                            }
                        }
                    },
                );
            });
    }

    fn draw_arena(&mut self, ctx: &egui::Context, screen_rect: egui::Rect, time: f32, pal: &Palette) {
        // 1. Floating Top Liquid Glass Capsule Bar
        egui::TopBottomPanel::top("arena_top_capsule")
            .frame(egui::Frame::NONE.inner_margin(Margin {
                left: 20,
                right: 20,
                top: 14,
                bottom: 6,
            }))
            .show_separator_line(false)
            .show(ctx, |ui| {
                liquid_glass_box(
                    ui,
                    screen_rect,
                    22.0,
                    Margin::symmetric(12, 7),
                    time,
                    pal,
                    0.64,
                    |ui| {
                        ui.horizontal(|ui| {
                            if icon_circle_button(
                                ui,
                                IconKind::BackArrow,
                                28.0,
                                false,
                                pal,
                                "Menu Utama",
                            ) {
                                self.screen = Screen::Home;
                            }
                            if quiet_button(ui, "Skenario", pal) {
                                self.open_setup(self.sim.mode);
                            }

                            ui.separator();

                            let context_title = if self.sim.mode == AppMode::Manual {
                                if self.sim.has_trained_advisor {
                                    format!(
                                        "{} · Manual (AI: {})",
                                        self.sim.env.scenario.title(),
                                        self.sim.active_model_name
                                    )
                                } else {
                                    format!("{} · Manual", self.sim.env.scenario.title())
                                }
                            } else {
                                format!(
                                    "{} · {}",
                                    self.sim.active_model_name,
                                    self.sim.env.scenario.title()
                                )
                            };
                            ui.label(
                                egui::RichText::new(context_title)
                                    .size(13.0)
                                    .strong()
                                    .color(pal.ink_primary),
                            );

                            ui.add_space(10.0);

                            // Fixed-width tabular metric slots — zero jitter & smooth pulse animation in Turbo!
                            match self.sim.mode {
                                AppMode::Train => {
                                    animated_stat_slot(
                                        ui,
                                        "Skor",
                                        &format!("{:>3}", self.hud.display_score),
                                        62.0,
                                        self.hud.score_pulse,
                                        pal.sage,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Best",
                                        &format!("{:>3}", self.hud.display_best),
                                        62.0,
                                        self.hud.best_pulse,
                                        pal.ochre,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Ep",
                                        &format!("{:>5}", self.hud.display_ep.round() as u64),
                                        68.0,
                                        self.hud.ep_pulse,
                                        pal.slate_blue,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Avg",
                                        &format!("{:>5.1}", self.hud.display_avg),
                                        72.0,
                                        0.0,
                                        pal.sage,
                                        pal,
                                    );
                                }
                                AppMode::WatchBot => {
                                    animated_stat_slot(
                                        ui,
                                        "Skor",
                                        &format!("{:>3}", self.hud.display_score),
                                        62.0,
                                        self.hud.score_pulse,
                                        pal.sage,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Best",
                                        &format!("{:>3}", self.hud.display_best),
                                        62.0,
                                        self.hud.best_pulse,
                                        pal.ochre,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Avg",
                                        &format!("{:>5.1}", self.hud.display_avg),
                                        72.0,
                                        0.0,
                                        pal.sage,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Game",
                                        &format!("{:>3}", self.sim.eval_games),
                                        68.0,
                                        0.0,
                                        pal.slate_blue,
                                        pal,
                                    );
                                }
                                AppMode::Manual => {
                                    animated_stat_slot(
                                        ui,
                                        "Skor",
                                        &format!("{:>3}", self.hud.display_score),
                                        64.0,
                                        self.hud.score_pulse,
                                        pal.sage,
                                        pal,
                                    );
                                    animated_stat_slot(
                                        ui,
                                        "Panjang",
                                        &format!("{:>3}", self.sim.env.snake.len()),
                                        84.0,
                                        0.0,
                                        pal.slate_blue,
                                        pal,
                                    );
                                }
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let (icon, tip) = self.theme_icon();
                                if icon_circle_button(ui, icon, 28.0, false, pal, tip) {
                                    self.toggle_theme(ctx);
                                }
                                if capsule_button(ui, "Inspector", self.inspector_open, pal) {
                                    self.inspector_open = !self.inspector_open;
                                }
                                if capsule_button(ui, "Model", false, pal) {
                                    self.open_models(true);
                                }
                                if self.sim.mode == AppMode::Train
                                    && capsule_button(ui, "Simpan", false, pal)
                                {
                                    self.sim.save_active_model();
                                }
                            });
                        });
                    },
                );
            });

        // 2. Floating Bottom Liquid Glass Playback Capsule (cleanly centered!)
        egui::TopBottomPanel::bottom("arena_bottom_capsule")
            .frame(egui::Frame::NONE.inner_margin(Margin {
                left: 20,
                right: 20,
                top: 6,
                bottom: 16,
            }))
            .show_separator_line(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Center the floating capsule nicely across the bottom dock
                    let total_w = ui.available_width();
                    let approx_dock_w = match self.sim.mode {
                        AppMode::Train => 620.0,
                        AppMode::WatchBot => 540.0,
                        AppMode::Manual => 520.0,
                    };
                    let left_pad = ((total_w - approx_dock_w) * 0.5).max(0.0);
                    ui.add_space(left_pad);

                    liquid_glass_box(
                        ui,
                        screen_rect,
                        22.0,
                        Margin::symmetric(14, 7),
                        time,
                        pal,
                        0.66,
                        |ui| {
                            ui.horizontal(|ui| {
                                match self.sim.mode {
                                    AppMode::Train | AppMode::WatchBot => {
                                        let (play_icon, play_lbl) = if self.sim.running {
                                            (IconKind::Pause, "Jeda")
                                        } else {
                                            (IconKind::Play, "Mulai")
                                        };
                                        if icon_capsule_button(
                                            ui,
                                            play_icon,
                                            play_lbl,
                                            self.sim.running,
                                            pal,
                                        ) {
                                            if !self.sim.started {
                                                self.sim.start_session();
                                            } else {
                                                self.sim.running = !self.sim.running;
                                            }
                                        }
                                        if icon_capsule_button(
                                            ui,
                                            IconKind::StepNext,
                                            "Step",
                                            false,
                                            pal,
                                        ) {
                                            self.sim.started = true;
                                            self.sim.running = false;
                                            self.sim.step_once();
                                            self.sim.last_neural =
                                                self.sim.agent.neural_snapshot(&self.sim.current_obs);
                                        }

                                        ui.separator();

                                        for preset in SpeedPreset::ALL {
                                            if capsule_button(
                                                ui,
                                                preset.label(),
                                                self.sim.speed == preset,
                                                pal,
                                            ) {
                                                self.sim.speed = preset;
                                                if self.sim.started {
                                                    self.sim.running = true;
                                                }
                                            }
                                        }

                                        if self.sim.mode == AppMode::Train {
                                            ui.separator();
                                            let burst = if self.sim.agent.kind() == AgentKind::DoubleDqn {
                                                100
                                            } else {
                                                500
                                            };
                                            if capsule_button(ui, &format!("+{burst} Ep"), false, pal) {
                                                self.sim.train_burst(burst);
                                            }
                                            if capsule_button(ui, "Uji Bot", false, pal) {
                                                self.sim.set_mode(AppMode::WatchBot);
                                            }
                                        } else {
                                            ui.separator();
                                            if capsule_button(ui, "Lanjut Latih", false, pal) {
                                                self.sim.set_mode(AppMode::Train);
                                            }
                                            if capsule_button(ui, "Manual", false, pal) {
                                                self.sim.set_mode(AppMode::Manual);
                                            }
                                        }

                                        ui.separator();
                                        if capsule_button(ui, "Sensor", self.sim.show_sensors, pal) {
                                            self.sim.show_sensors = !self.sim.show_sensors;
                                        }
                                    }
                                    AppMode::Manual => {
                                        if icon_capsule_button(
                                            ui,
                                            IconKind::Refresh,
                                            "Ulang",
                                            false,
                                            pal,
                                        ) {
                                            self.sim.current_obs = self.sim.env.reset();
                                            self.sim.running = true;
                                        }
                                        let ai_lbl = if self.sim.has_trained_advisor {
                                            "Saran AI"
                                        } else {
                                            "Pilih Saran AI"
                                        };
                                        if capsule_button(
                                            ui,
                                            ai_lbl,
                                            self.sim.has_trained_advisor
                                                && self.sim.show_ai_hint_in_manual,
                                            pal,
                                        ) {
                                            if self.sim.has_trained_advisor {
                                                self.sim.show_ai_hint_in_manual =
                                                    !self.sim.show_ai_hint_in_manual;
                                            } else {
                                                self.open_setup(AppMode::Manual);
                                                self.manual_use_advisor = true;
                                            }
                                        }
                                        if capsule_button(ui, "Sensor", self.sim.show_sensors, pal) {
                                            self.sim.show_sensors = !self.sim.show_sensors;
                                        }
                                        ui.separator();
                                        ui.label(
                                            egui::RichText::new("WASD / Panah · Spasi untuk jeda")
                                                .size(12.0)
                                                .color(pal.ink_muted),
                                        );
                                    }
                                }
                            });
                        },
                    );
                });
            });

        // 3. Optional Progressive-Disclosure Floating Inspector Sheet (Right)
        if self.inspector_open {
            let panel_w = (screen_rect.width() * 0.31).clamp(350.0, 420.0);
            egui::SidePanel::right("arena_inspector_sheet")
                .exact_width(panel_w)
                .resizable(false)
                .frame(egui::Frame::NONE.inner_margin(Margin {
                    left: 6,
                    right: 20,
                    top: 6,
                    bottom: 6,
                }))
                .show_separator_line(false)
                .show(ctx, |ui| {
                    liquid_glass_box(
                        ui,
                        screen_rect,
                        22.0,
                        Margin::same(16),
                        time,
                        pal,
                        0.66,
                        |ui| {
                            ui.horizontal(|ui| {
                                for (tab, lbl) in [
                                    (InspectorTab::Brain, "Otak"),
                                    (InspectorTab::Progress, "Progres"),
                                    (InspectorTab::Tune, "Setelan"),
                                ] {
                                    if capsule_button(ui, lbl, self.inspector_tab == tab, pal) {
                                        self.inspector_tab = tab;
                                    }
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if icon_circle_button(
                                            ui,
                                            IconKind::Close,
                                            26.0,
                                            false,
                                            pal,
                                            "Tutup Inspector",
                                        ) {
                                            self.inspector_open = false;
                                        }
                                    },
                                );
                            });

                            ui.add_space(12.0);

                            egui::ScrollArea::vertical()
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    match self.inspector_tab {
                                        InspectorTab::Brain => {
                                            neural_viz::draw_q_decision_hud(ui, &self.sim, pal);
                                            ui.add_space(12.0);
                                            if let Some(snap) = &self.sim.last_neural {
                                                neural_viz::draw_neural_network_panel(ui, snap, pal);
                                            } else {
                                                neural_viz::draw_tabular_inspector(ui, &self.sim, pal);
                                            }
                                        }
                                        InspectorTab::Progress => {
                                            charts::draw_learning_chart(ui, &self.sim.history, pal);
                                            ui.add_space(12.0);
                                            let loss_lbl = if self.sim.agent.kind() == AgentKind::DoubleDqn {
                                                "Loss Jaringan (Huber)"
                                            } else {
                                                "Selisih Belajar (δ²)"
                                            };
                                            charts::draw_loss_chart(ui, &self.sim.history, loss_lbl, pal);
                                            ui.add_space(12.0);
                                            charts::draw_death_breakdown(ui, &self.sim.deaths, pal);
                                        }
                                        InspectorTab::Tune => {
                                            ui.label(
                                                egui::RichText::new("Parameter Belajar")
                                                    .size(13.5)
                                                    .strong()
                                                    .color(pal.ink_primary),
                                            );
                                            ui.label(
                                                egui::RichText::new(self.sim.agent.kind().summary())
                                                    .size(11.5)
                                                    .color(pal.ink_secondary),
                                            );
                                            ui.add_space(10.0);

                                            let is_dqn = self.sim.agent.kind() == AgentKind::DoubleDqn;
                                            let p = self.sim.agent.params_mut();

                                            ui.horizontal(|ui| {
                                                ui.label("Learning Rate (α)");
                                                let r = if is_dqn { 0.0001..=0.01 } else { 0.001..=0.5 };
                                                ui.add(egui::Slider::new(&mut p.learning_rate, r).logarithmic(true));
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Discount (γ)");
                                                ui.add(egui::Slider::new(&mut p.discount_factor, 0.5..=0.99));
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Eksplorasi (ε)");
                                                ui.add(egui::Slider::new(&mut p.epsilon, 0.0..=1.0));
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Peluruhan ε");
                                                ui.add(egui::Slider::new(&mut p.epsilon_decay, 0.98..=0.9999));
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Panduan Jarak");
                                                ui.add(egui::Slider::new(
                                                    &mut self.sim.env.rewards.distance_shaping,
                                                    0.0..=0.4,
                                                ));
                                            });

                                            ui.add_space(10.0);
                                            ui.checkbox(&mut self.sim.show_food_vector, "Tampilkan garis arah makanan");

                                            ui.add_space(14.0);
                                            ui.horizontal(|ui| {
                                                if capsule_button(ui, "Reset Agen", false, pal) {
                                                    self.sim.reset_agent();
                                                }
                                                if capsule_button(ui, "Simpan / Muat", false, pal) {
                                                    self.open_models(true);
                                                }
                                            });
                                        }
                                    }
                                });
                        },
                    );
                });
        }

        // 4. Content Layer: Unobstructed Snake Arena in the Center
        let mut board_area_rect = screen_rect;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.inner_margin(Margin::symmetric(12, 4)))
            .show(ctx, |ui| {
                board_area_rect = ui.max_rect();
                board::draw_snake_board(ui, &self.sim, pal, time, false);
            });

        // 5. Calm "Ready to Start" Liquid Glass Gate (waits for explicit Start instead of auto-running!)
        if !self.sim.started {
            let center = board_area_rect.center();
            egui::Area::new(egui::Id::new("arena_ready_gate"))
                .fixed_pos(egui::pos2(center.x - 160.0, center.y - 76.0))
                .show(ctx, |ui| {
                    liquid_glass_box(
                        ui,
                        screen_rect,
                        22.0,
                        Margin::same(20),
                        time,
                        pal,
                        0.78,
                        |ui| {
                            ui.set_width(280.0);
                            ui.vertical_centered(|ui| {
                                let (title, subtitle, cta) = match self.sim.mode {
                                    AppMode::Train => (
                                        "Siap Melatih Agen",
                                        format!(
                                            "{} · {} — tekan Mulai atau Step",
                                            self.sim.env.scenario.title(),
                                            self.sim.agent.kind().title()
                                        ),
                                        "Mulai Latihan",
                                    ),
                                    AppMode::WatchBot => (
                                        "Siap Menonton Bot",
                                        format!(
                                            "{} · {} (Mode Evaluasi)",
                                            self.sim.env.scenario.title(),
                                            self.sim.agent.kind().title()
                                        ),
                                        "Mulai Tonton",
                                    ),
                                    AppMode::Manual => (
                                        "Siap Bermain",
                                        "Gunakan WASD atau Tombol Panah".to_string(),
                                        "Mulai Main",
                                    ),
                                };

                                ui.label(
                                    egui::RichText::new(title)
                                        .size(17.0)
                                        .strong()
                                        .color(pal.ink_primary),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    egui::RichText::new(subtitle)
                                        .size(12.0)
                                        .color(pal.ink_secondary),
                                );
                                ui.add_space(14.0);
                                if icon_capsule_button(ui, IconKind::Play, cta, true, pal) {
                                    self.sim.start_session();
                                }
                            });
                        },
                    );
                });
        }

        // Subtle floating status toast
        if let Some((msg, ts)) = &self.sim.status_message {
            if ts.elapsed().as_secs_f32() < 3.5 {
                egui::Area::new(egui::Id::new("arena_toast"))
                    .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 68.0))
                    .show(ctx, |ui| {
                        liquid_glass_box(
                            ui,
                            screen_rect,
                            14.0,
                            Margin::symmetric(14, 6),
                            time,
                            pal,
                            0.74,
                            |ui| {
                                ui.label(egui::RichText::new(msg).size(12.0).color(pal.ink_primary));
                            },
                        );
                    });
            }
        }
    }
}

impl eframe::App for SnakeRlApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        let elapsed_secs = (now - self.start_time).as_secs_f32();
        let pal = Palette::for_mode(self.theme_mode);

        self.handle_keyboard(ctx);

        match self.screen {
            Screen::Home => self.demo_sim.tick(dt),
            Screen::Arena => {
                self.sim.tick(dt);
                self.hud.update(&self.sim, dt as f32);
            }
            _ => {}
        }

        ctx.request_repaint();

        let screen_rect = ctx.screen_rect();
        let bg_painter = ctx.layer_painter(egui::LayerId::background());
        let (eat_p, death_p) = if matches!(self.screen, Screen::Arena) {
            (self.sim.last_eat_flash, self.sim.last_death_flash)
        } else {
            (0.0, 0.0)
        };
        shader::paint_liquid_backdrop(
            &bg_painter,
            screen_rect,
            elapsed_secs,
            pal.is_dark,
            eat_p,
            death_p,
        );

        match self.screen {
            Screen::Home => self.draw_home(ctx, screen_rect, elapsed_secs, &pal),
            Screen::Setup { target_mode } => {
                self.draw_setup(ctx, screen_rect, elapsed_secs, &pal, target_mode)
            }
            Screen::Arena => self.draw_arena(ctx, screen_rect, elapsed_secs, &pal),
            Screen::Models { from_arena } => {
                self.draw_models_screen(ctx, screen_rect, elapsed_secs, &pal, from_arena)
            }
        }
    }
}

/// Fixed-width tabular metric chip with gentle glow pulse when values climb (zero Turbo flicker!).
fn animated_stat_slot(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    width: f32,
    pulse: f32,
    accent: Color32,
    pal: &Palette,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 24.0), egui::Sense::hover());
    let painter = ui.painter();

    if pulse > 0.02 {
        let glow_alpha = (pulse * 44.0) as u8;
        painter.rect_filled(
            rect,
            CornerRadius::same(8),
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), glow_alpha),
        );
    }

    let lbl_galley = painter.layout_no_wrap(
        label.to_string(),
        egui::FontId::proportional(11.5),
        pal.ink_muted,
    );
    let val_col = if pulse > 0.15 {
        accent
    } else {
        pal.ink_primary
    };
    let val_galley = painter.layout_no_wrap(
        value.to_string(),
        egui::FontId::monospace(12.5),
        val_col,
    );

    let y_lbl = rect.center().y - lbl_galley.size().y * 0.5;
    let y_val = rect.center().y - val_galley.size().y * 0.5;
    painter.galley(egui::pos2(rect.left() + 5.0, y_lbl), lbl_galley, pal.ink_muted);
    painter.galley(
        egui::pos2(rect.right() - val_galley.size().x - 5.0, y_val),
        val_galley,
        val_col,
    );
}

/// Exact fixed-size selectable card inside the Setup sheet — guarantees pixel-perfect grid alignment.
fn fixed_option_card(
    ui: &mut egui::Ui,
    size: Vec2,
    selected: bool,
    pal: &Palette,
    add_contents: impl FnOnce(&mut egui::Ui),
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered();

    let fill = if selected {
        Color32::from_rgba_unmultiplied(pal.sage.r(), pal.sage.g(), pal.sage.b(), 28)
    } else if hovered {
        pal.pill_hover
    } else {
        pal.inset_well
    };
    let stroke = if selected {
        Stroke::new(1.5_f32, pal.sage)
    } else if hovered {
        Stroke::new(1.0_f32, pal.ink_muted)
    } else {
        Stroke::new(0.8_f32, pal.hairline)
    };

    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(14), fill);
    painter.rect_stroke(rect, CornerRadius::same(14), stroke, StrokeKind::Inside);

    let inner_rect = rect.shrink(12.0);
    let mut child_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner_rect)
            .layout(egui::Layout::top_down(egui::Align::LEFT)),
    );
    child_ui.set_clip_rect(inner_rect);
    add_contents(&mut child_ui);

    resp.clicked()
}

/// Exact full-width inset container card for the Models Library sheet.
fn full_width_inset_card(
    ui: &mut egui::Ui,
    total_width: f32,
    pal: &Palette,
    add_contents: impl FnOnce(&mut egui::Ui, f32),
) {
    let pad = 14.0;
    let inner_w = total_width - pad * 2.0;
    egui::Frame::NONE
        .fill(pal.inset_well)
        .stroke(Stroke::new(0.8_f32, pal.hairline))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(pad as i8))
        .show(ui, |ui| {
            ui.set_width(inner_w);
            add_contents(ui, inner_w);
        });
}

/// 2x2 pixel-aligned Scenario picker grid shared between Train & Manual setup.
fn draw_scenario_grid(
    ui: &mut egui::Ui,
    content_w: f32,
    gap: f32,
    selected_scenario: &mut ScenarioKind,
    pal: &Palette,
) -> bool {
    let mut changed = false;
    let scen_w = (content_w - gap) * 0.5;
    let scen_h = 72.0;
    let rows = [
        [ScenarioKind::Classic, ScenarioKind::Compact],
        [ScenarioKind::Wide, ScenarioKind::Obstacles],
    ];
    for (row_idx, pair) in rows.iter().enumerate() {
        if row_idx > 0 {
            ui.add_space(gap);
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for &scen in pair {
                let selected = *selected_scenario == scen;
                if fixed_option_card(ui, Vec2::new(scen_w, scen_h), selected, pal, |ui| {
                    ui.horizontal_centered(|ui| {
                        board::draw_scenario_preview(ui, scen, pal);
                        ui.add_space(8.0);
                        ui.vertical(|ui| {
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new(scen.title())
                                    .size(14.0)
                                    .strong()
                                    .color(pal.ink_primary),
                            );
                            ui.label(
                                egui::RichText::new(scen.subtitle())
                                    .size(11.5)
                                    .color(pal.ink_secondary),
                            );
                        });
                    });
                }) {
                    *selected_scenario = scen;
                    changed = true;
                }
            }
        });
    }
    changed
}

/// Selectable Model Picker list (used for Retrain Existing Model & Manual AI Hint Advisor).
fn draw_model_picker_list(
    ui: &mut egui::Ui,
    content_w: f32,
    max_height: f32,
    models: &[ModelEntry],
    selected_path: &mut Option<PathBuf>,
    highlight_scenario: Option<ScenarioKind>,
    pal: &Palette,
) {
    egui::ScrollArea::vertical()
        .max_height(max_height)
        .show(ui, |ui| {
            ui.set_width(content_w);
            ui.spacing_mut().item_spacing.y = 8.0;
            for entry in models {
                let is_selected = selected_path.as_ref() == Some(&entry.path);
                let matches_scen = highlight_scenario == Some(entry.scenario);
                if fixed_option_card(
                    ui,
                    Vec2::new(content_w, 68.0),
                    is_selected,
                    pal,
                    |ui| {
                        ui.horizontal_centered(|ui| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(&entry.name)
                                            .size(13.5)
                                            .strong()
                                            .color(pal.ink_primary),
                                    );
                                    if matches_scen {
                                        ui.label(
                                            egui::RichText::new("· Cocok")
                                                .size(11.0)
                                                .strong()
                                                .color(pal.sage),
                                        );
                                    }
                                });
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} · {} · {} ep · Best {}",
                                        entry.agent_kind.title(),
                                        entry.scenario.title(),
                                        entry.episodes_trained,
                                        entry.best_score
                                    ))
                                    .size(11.5)
                                    .color(pal.ink_secondary),
                                );
                            });

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let badge = if is_selected { "Dipilih" } else { "Pilih" };
                                    ui.label(
                                        egui::RichText::new(badge)
                                            .size(11.5)
                                            .strong()
                                            .color(if is_selected {
                                                pal.sage
                                            } else {
                                                pal.ink_muted
                                            }),
                                    );
                                },
                            );
                        });
                    },
                ) {
                    *selected_path = Some(entry.path.clone());
                }
            }
        });
}

fn danger_capsule(ui: &mut egui::Ui, label: &str, pal: &Palette) -> bool {
    let font = egui::FontId::proportional(12.5);
    let fg = Color32::from_rgb(252, 250, 246);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font, fg);
    let w = galley.size().x + 22.0;
    let h = 28.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(14), pal.terracotta);
    painter.galley(
        egui::pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
    resp.clicked()
}
