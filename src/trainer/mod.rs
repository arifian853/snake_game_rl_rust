use crate::agent::{
    AgentKind, AnyAgent, DecisionInfo, HyperParams, NeuralNetSnapshot, UpdateTelemetry,
};
use crate::env::{Action, DeathReason, Direction, Observation, RewardConfig, ScenarioKind, SnakeEnv};
use crate::storage::{self, ModelEntry};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MAX_HISTORY: usize = 600;
const ROLLING_WINDOW: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMode {
    Train,
    WatchBot,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeedPreset {
    Slow,
    Normal,
    Fast,
    Turbo,
}

impl SpeedPreset {
    pub const ALL: [SpeedPreset; 4] = [
        SpeedPreset::Slow,
        SpeedPreset::Normal,
        SpeedPreset::Fast,
        SpeedPreset::Turbo,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            SpeedPreset::Slow => "0.5×",
            SpeedPreset::Normal => "1×",
            SpeedPreset::Fast => "5×",
            SpeedPreset::Turbo => "Turbo",
        }
    }

    pub const fn steps_per_sec(self) -> f64 {
        match self {
            SpeedPreset::Slow => 5.0,
            SpeedPreset::Normal => 14.0,
            SpeedPreset::Fast => 70.0,
            SpeedPreset::Turbo => 12_000.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EpisodePoint {
    pub episode: u64,
    pub score: u32,
    pub rolling_avg: f32,
    pub epsilon: f32,
    pub avg_loss: f32,
}

#[derive(Debug, Clone, Default)]
pub struct DeathBreakdown {
    pub wall: u64,
    pub self_col: u64,
    pub starvation: u64,
    pub victory: u64,
}

impl DeathBreakdown {
    pub fn record(&mut self, reason: Option<DeathReason>) {
        match reason {
            Some(DeathReason::WallCollision) => self.wall += 1,
            Some(DeathReason::SelfCollision) => self.self_col += 1,
            Some(DeathReason::Starvation) => self.starvation += 1,
            Some(DeathReason::Victory) => self.victory += 1,
            None => {}
        }
    }

    pub fn total(&self) -> u64 {
        self.wall + self.self_col + self.starvation + self.victory
    }
}

pub struct SimulationEngine {
    pub env: SnakeEnv,
    pub agent: AnyAgent,
    pub mode: AppMode,
    pub speed: SpeedPreset,
    pub running: bool,
    pub started: bool,

    // Visual overlays
    pub show_sensors: bool,
    pub show_food_vector: bool,
    pub show_ai_hint_in_manual: bool,
    pub manual_fps: f64,

    // Live episode state
    pub current_obs: Observation,
    pub last_decision: Option<DecisionInfo>,
    pub last_update: Option<UpdateTelemetry>,
    pub last_neural: Option<NeuralNetSnapshot>,
    pub last_death_flash: f32,
    pub last_eat_flash: f32,
    pub last_death_reason: Option<DeathReason>,

    // Telemetry
    pub episodes: u64,
    pub best_score: u32,
    pub eval_games: u64,
    pub eval_total_score: u64,
    pub eval_best_score: u32,
    pub recent_scores: VecDeque<u32>,
    pub history: VecDeque<EpisodePoint>,
    pub deaths: DeathBreakdown,
    pub saved_models: Vec<ModelEntry>,
    pub active_model_name: String,
    pub active_model_path: Option<PathBuf>,
    pub has_trained_advisor: bool,
    pub status_message: Option<(String, Instant)>,

    step_accumulator: f64,
    episode_loss_sum: f64,
    episode_loss_count: u64,
    manual_dir_queue: VecDeque<Direction>,
}

impl SimulationEngine {
    pub fn new(scenario: ScenarioKind, kind: AgentKind) -> Self {
        let mut env = SnakeEnv::from_scenario(scenario, RewardConfig::default());
        let agent = AnyAgent::new(kind);
        let obs = env.observe();
        let neural = agent.neural_snapshot(&obs);
        let saved_models = storage::list_models();

        Self {
            env,
            agent,
            mode: AppMode::Train,
            speed: SpeedPreset::Normal,
            running: false,
            started: false,
            show_sensors: true,
            show_food_vector: false,
            show_ai_hint_in_manual: true,
            manual_fps: 9.0,
            current_obs: obs,
            last_decision: None,
            last_update: None,
            last_neural: neural,
            last_death_flash: 0.0,
            last_eat_flash: 0.0,
            last_death_reason: None,
            episodes: 0,
            best_score: 0,
            eval_games: 0,
            eval_total_score: 0,
            eval_best_score: 0,
            recent_scores: VecDeque::with_capacity(ROLLING_WINDOW),
            history: VecDeque::with_capacity(MAX_HISTORY),
            deaths: DeathBreakdown::default(),
            saved_models,
            active_model_name: String::from("dqn-classic-1"),
            active_model_path: None,
            has_trained_advisor: false,
            status_message: None,
            step_accumulator: 0.0,
            episode_loss_sum: 0.0,
            episode_loss_count: 0,
            manual_dir_queue: VecDeque::with_capacity(3),
        }
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status_message = Some((msg.into(), Instant::now()));
    }

    pub fn refresh_models(&mut self) {
        self.saved_models = storage::list_models();
    }

    pub fn configure_new_training(
        &mut self,
        model_name: &str,
        scenario: ScenarioKind,
        kind: AgentKind,
    ) {
        self.env.set_scenario(scenario);
        self.agent = AnyAgent::new(kind);
        self.reset_training_metrics();
        self.mode = AppMode::Train;
        self.manual_dir_queue.clear();
        self.step_accumulator = 0.0;
        self.current_obs = self.env.reset();
        self.last_neural = self.agent.neural_snapshot(&self.current_obs);
        self.running = false;
        self.started = false;
        self.has_trained_advisor = true;

        let clean_name = if model_name.trim().is_empty() {
            Self::default_model_name(scenario, kind)
        } else {
            model_name.trim().to_string()
        };
        let slug = storage::sanitize_filename(&clean_name);
        self.active_model_name = clean_name;
        self.active_model_path = Some(storage::models_dir().join(format!("{slug}.json")));
    }

    pub fn configure_manual(&mut self, scenario: ScenarioKind, advisor_model: Option<&Path>) {
        self.env.set_scenario(scenario);
        self.mode = AppMode::Manual;
        self.manual_dir_queue.clear();
        self.step_accumulator = 0.0;

        if let Some(path) = advisor_model {
            if let Ok(ckpt) = storage::load_checkpoint(path) {
                self.agent = ckpt.agent;
                self.episodes = ckpt.episodes_trained;
                self.best_score = ckpt.best_score;
                self.active_model_name = ckpt.name;
                self.active_model_path = Some(path.to_path_buf());
                self.has_trained_advisor = true;
                self.show_ai_hint_in_manual = true;
            } else {
                self.has_trained_advisor = false;
                self.show_ai_hint_in_manual = false;
            }
        } else {
            self.has_trained_advisor = false;
            self.show_ai_hint_in_manual = false;
        }

        self.current_obs = self.env.reset();
        self.last_neural = self.agent.neural_snapshot(&self.current_obs);
        self.running = false;
        self.started = false;
    }

    pub fn default_model_name(scenario: ScenarioKind, kind: AgentKind) -> String {
        let alg = match kind {
            AgentKind::ClassicQ => "qtable",
            AgentKind::DoubleQ => "doubleq",
            AgentKind::DoubleDqn => "dqn",
        };
        let scen = scenario.title().to_ascii_lowercase();
        storage::next_unique_model_name(&format!("{alg}-{scen}"))
    }

    pub fn start_session(&mut self) {
        self.started = true;
        self.running = true;
    }

    pub fn reset_agent(&mut self) {
        let kind = self.agent.kind();
        let params = HyperParams::default_for(kind);
        self.agent = match kind {
            AgentKind::ClassicQ => AnyAgent::ClassicQ(crate::agent::ClassicQLearning::new(params)),
            AgentKind::DoubleQ => AnyAgent::DoubleQ(crate::agent::DoubleQLearning::new(params)),
            AgentKind::DoubleDqn => AnyAgent::DoubleDqn(crate::agent::DoubleDqnAgent::new(params)),
        };
        self.reset_training_metrics();
        self.current_obs = self.env.reset();
        self.last_neural = self.agent.neural_snapshot(&self.current_obs);
        self.set_status("Agen direset ke awal.");
    }

    fn reset_training_metrics(&mut self) {
        self.episodes = 0;
        self.best_score = 0;
        self.eval_games = 0;
        self.eval_total_score = 0;
        self.eval_best_score = 0;
        self.recent_scores.clear();
        self.history.clear();
        self.deaths = DeathBreakdown::default();
        self.last_decision = None;
        self.last_update = None;
        self.episode_loss_sum = 0.0;
        self.episode_loss_count = 0;
        self.step_accumulator = 0.0;
    }

    pub fn set_mode(&mut self, mode: AppMode) {
        self.mode = mode;
        self.manual_dir_queue.clear();
        self.step_accumulator = 0.0;
        self.current_obs = self.env.reset();
        self.last_neural = self.agent.neural_snapshot(&self.current_obs);
        self.running = true;
        if mode == AppMode::WatchBot {
            self.eval_games = 0;
            self.eval_total_score = 0;
            self.eval_best_score = 0;
        }
    }

    pub fn queue_manual_direction(&mut self, desired: Direction) {
        let reference_dir = self
            .manual_dir_queue
            .back()
            .copied()
            .unwrap_or(self.env.direction);
        if desired != reference_dir
            && desired != reference_dir.opposite()
            && self.manual_dir_queue.len() < 3
        {
            self.manual_dir_queue.push_back(desired);
        }
    }

    pub fn rolling_average(&self) -> f32 {
        if self.recent_scores.is_empty() {
            return 0.0;
        }
        let sum: u32 = self.recent_scores.iter().copied().sum();
        sum as f32 / self.recent_scores.len() as f32
    }

    pub fn eval_average(&self) -> f32 {
        if self.eval_games == 0 {
            return 0.0;
        }
        self.eval_total_score as f32 / self.eval_games as f32
    }

    pub fn suggested_model_name(&self) -> String {
        if !self.active_model_name.trim().is_empty() {
            self.active_model_name.clone()
        } else {
            Self::default_model_name(self.env.scenario, self.agent.kind())
        }
    }

    /// Saves updates directly to the currently active model file (in-place update, prevents file clutter!).
    pub fn save_active_model(&mut self) {
        let name = self.suggested_model_name();
        let target_path = self.active_model_path.clone().unwrap_or_else(|| {
            let slug = storage::sanitize_filename(&name);
            storage::models_dir().join(format!("{slug}.json"))
        });
        match storage::save_checkpoint(
            &target_path,
            &name,
            self.env.scenario,
            self.episodes,
            self.best_score,
            &self.agent,
        ) {
            Ok(()) => {
                self.active_model_name = name.clone();
                self.active_model_path = Some(target_path);
                self.refresh_models();
                self.set_status(format!("Model \"{name}\" diperbarui."));
            }
            Err(e) => self.set_status(e),
        }
    }

    /// Save As: creates a new named model file and makes it the active model.
    pub fn save_as_new_model(&mut self, name: &str) {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            self.set_status("Nama model tidak boleh kosong.");
            return;
        }
        match storage::save_named_model(
            trimmed,
            self.env.scenario,
            self.episodes,
            self.best_score,
            &self.agent,
        ) {
            Ok(path) => {
                self.active_model_name = trimmed.to_string();
                self.active_model_path = Some(path);
                self.refresh_models();
                self.set_status(format!("Model baru \"{trimmed}\" tersimpan."));
            }
            Err(e) => self.set_status(e),
        }
    }

    pub fn load_model_from_path(&mut self, path: &Path, target_mode: AppMode) -> bool {
        match storage::load_checkpoint(path) {
            Ok(ckpt) => {
                self.env.set_scenario(ckpt.scenario);
                self.agent = ckpt.agent;
                self.reset_training_metrics();
                self.episodes = ckpt.episodes_trained;
                self.best_score = ckpt.best_score;
                self.active_model_name = ckpt.name.clone();
                self.active_model_path = Some(path.to_path_buf());
                self.has_trained_advisor = true;
                self.mode = target_mode;
                self.current_obs = self.env.reset();
                self.last_neural = self.agent.neural_snapshot(&self.current_obs);
                self.running = false;
                self.started = false;
                self.set_status(format!("Model \"{}\" dimuat.", ckpt.name));
                true
            }
            Err(e) => {
                self.set_status(e);
                false
            }
        }
    }

    pub fn rename_model_path(&mut self, path: &Path, new_name: &str) -> bool {
        match storage::rename_model(path, new_name) {
            Ok(new_path) => {
                if self.active_model_path.as_deref() == Some(path) {
                    self.active_model_name = new_name.trim().to_string();
                    self.active_model_path = Some(new_path);
                }
                self.refresh_models();
                self.set_status(format!("Nama diubah menjadi \"{}\".", new_name.trim()));
                true
            }
            Err(e) => {
                self.set_status(e);
                false
            }
        }
    }

    pub fn delete_model_path(&mut self, path: &Path) {
        match storage::delete_model(path) {
            Ok(()) => {
                if self.active_model_path.as_deref() == Some(path) {
                    self.active_model_path = None;
                }
                self.refresh_models();
                self.set_status("Model dihapus.");
            }
            Err(e) => self.set_status(e),
        }
    }

    pub fn step_once(&mut self) {
        if self.env.game_over {
            self.current_obs = self.env.reset();
            self.manual_dir_queue.clear();
            self.last_neural = self.agent.neural_snapshot(&self.current_obs);
            return;
        }

        match self.mode {
            AppMode::Train => {
                let decision = self.agent.select_action(&self.current_obs, false);
                let out = self.env.step(decision.action);
                let upd = self.agent.learn(
                    &self.current_obs,
                    decision.action,
                    out.reward,
                    &out.next_obs,
                    out.done,
                );

                if let Some(loss) = upd.loss {
                    self.episode_loss_sum += loss;
                    self.episode_loss_count += 1;
                }
                if out.ate_food {
                    self.last_eat_flash = 1.0;
                }

                self.last_decision = Some(decision);
                self.last_update = Some(upd);

                if out.done {
                    self.finish_training_episode(out.death_reason);
                    self.current_obs = self.env.reset();
                } else {
                    self.current_obs = out.next_obs;
                }
            }
            AppMode::WatchBot => {
                let decision = self.agent.select_action(&self.current_obs, true);
                let out = self.env.step(decision.action);
                if out.ate_food {
                    self.last_eat_flash = 1.0;
                }
                self.last_decision = Some(decision);
                self.last_update = None;

                if out.done {
                    self.eval_games += 1;
                    self.eval_total_score += self.env.score as u64;
                    if self.env.score > self.eval_best_score {
                        self.eval_best_score = self.env.score;
                    }
                    self.last_death_reason = out.death_reason;
                    self.last_death_flash = 1.0;
                    self.current_obs = self.env.reset();
                } else {
                    self.current_obs = out.next_obs;
                }
            }
            AppMode::Manual => {
                let q = self.agent.eval_q(&self.current_obs);
                let best_ai_action = Action::from_index(crate::agent::argmax3_tie_break(q));
                self.last_decision = Some(DecisionInfo {
                    action: best_ai_action,
                    q_values: q,
                    was_exploration: false,
                    state_key: self.current_obs.smart_bits as usize,
                });

                let action = if let Some(desired_dir) = self.manual_dir_queue.pop_front() {
                    self.env.direction_to_action(desired_dir)
                } else {
                    Action::Straight
                };

                let out = self.env.step(action);
                if out.ate_food {
                    self.last_eat_flash = 1.0;
                }
                if out.done {
                    self.last_death_reason = out.death_reason;
                    self.last_death_flash = 1.0;
                }
                self.current_obs = out.next_obs;
            }
        }
    }

    fn finish_training_episode(&mut self, death_reason: Option<DeathReason>) {
        self.episodes += 1;
        let score = self.env.score;
        if score > self.best_score {
            self.best_score = score;
        }
        self.deaths.record(death_reason);
        self.last_death_reason = death_reason;
        self.last_death_flash = 1.0;

        if self.recent_scores.len() >= ROLLING_WINDOW {
            self.recent_scores.pop_front();
        }
        self.recent_scores.push_back(score);

        self.agent.decay_epsilon();

        let avg_loss = if self.episode_loss_count > 0 {
            (self.episode_loss_sum / self.episode_loss_count as f64) as f32
        } else {
            0.0
        };
        self.episode_loss_sum = 0.0;
        self.episode_loss_count = 0;

        let rolling = self.rolling_average();
        let eps = self.agent.params().epsilon as f32;

        if self.history.len() >= MAX_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(EpisodePoint {
            episode: self.episodes,
            score,
            rolling_avg: rolling,
            epsilon: eps,
            avg_loss,
        });
    }

    pub fn train_burst(&mut self, target_episodes: u64) {
        self.started = true;
        let prev_mode = self.mode;
        self.mode = AppMode::Train;
        let start_ep = self.episodes;
        let deadline = Instant::now() + Duration::from_millis(240);

        while self.episodes - start_ep < target_episodes && Instant::now() < deadline {
            self.step_once();
        }
        self.last_neural = self.agent.neural_snapshot(&self.current_obs);
        let done_eps = self.episodes - start_ep;
        self.mode = prev_mode;
        self.set_status(format!(
            "+{done_eps} episode selesai · Best skor {}",
            self.best_score
        ));
    }

    pub fn tick(&mut self, dt_secs: f64) {
        let dt = dt_secs.min(0.08);
        self.last_death_flash = (self.last_death_flash - (dt as f32 * 2.5)).max(0.0);
        self.last_eat_flash = (self.last_eat_flash - (dt as f32 * 3.0)).max(0.0);

        if !self.running {
            return;
        }

        let rate = match self.mode {
            AppMode::Manual => {
                if self.env.game_over {
                    return;
                }
                self.manual_fps
            }
            AppMode::WatchBot => match self.speed {
                SpeedPreset::Slow => 6.0,
                SpeedPreset::Normal => 14.0,
                SpeedPreset::Fast => 35.0,
                SpeedPreset::Turbo => 65.0,
            },
            AppMode::Train => self.speed.steps_per_sec(),
        };

        self.step_accumulator += dt * rate;
        let max_steps = (self.step_accumulator.floor() as usize).min(3_500);
        if max_steps == 0 {
            return;
        }
        self.step_accumulator -= max_steps as f64;
        if self.step_accumulator > 4.0 {
            self.step_accumulator = 0.0;
        }

        let frame_budget = Instant::now() + Duration::from_millis(8);
        let mut executed = 0usize;
        while executed < max_steps {
            self.step_once();
            executed += 1;
            if executed % 32 == 0 && Instant::now() >= frame_budget {
                break;
            }
        }

        self.last_neural = self.agent.neural_snapshot(&self.current_obs);
    }

    /// Plain-language Indonesian explanation of the agent's latest decision for learners.
    pub fn plain_explanation(&self) -> String {
        let Some(dec) = &self.last_decision else {
            return "Tekan Mulai atau Step untuk mengamati langkah agen.".to_string();
        };
        let obs = &self.current_obs;
        if dec.was_exploration {
            format!(
                "Agen memilih {} secara acak (eksplorasi) untuk menemukan pola baru.",
                dec.action.label().to_lowercase()
            )
        } else if obs.danger_straight && dec.action != Action::Straight {
            format!(
                "Ada halangan di depan, agen menghindar dengan belok {}.",
                dec.action.label().to_lowercase()
            )
        } else {
            format!(
                "Agen memilih {} karena memiliki nilai perkiraan (Q) tertinggi ({:+.2}).",
                dec.action.label().to_lowercase(),
                dec.q_values[dec.action.as_index()]
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_q_and_double_q_learn_positively() {
        for kind in [AgentKind::ClassicQ, AgentKind::DoubleQ] {
            let mut sim = SimulationEngine::new(ScenarioKind::Classic, kind);
            sim.agent.params_mut().epsilon_decay = 0.985;
            while sim.episodes < 350 {
                sim.step_once();
            }
            assert!(
                sim.best_score >= 5,
                "{:?} should reach score >= 5 within 350 episodes, got best={}",
                kind,
                sim.best_score
            );
        }
    }

    #[test]
    fn checkpoint_roundtrip_all_agents() {
        for kind in AgentKind::ALL {
            let mut sim = SimulationEngine::new(ScenarioKind::Obstacles, kind);
            for _ in 0..30 {
                sim.step_once();
            }
            let tmp = std::env::temp_dir().join(format!("snake_rl_v2_test_{:?}.json", kind));
            storage::save_checkpoint(
                &tmp,
                "Test Model",
                ScenarioKind::Obstacles,
                sim.episodes,
                sim.best_score,
                &sim.agent,
            )
            .expect("save should succeed");
            let loaded = storage::load_checkpoint(&tmp).expect("load should succeed");
            assert_eq!(loaded.agent.kind(), kind);
            assert_eq!(loaded.scenario, ScenarioKind::Obstacles);
            assert_eq!(loaded.name, "Test Model");
            let _ = std::fs::remove_file(&tmp);
        }
    }
}
