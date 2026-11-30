pub mod double_q;
pub mod dqn;
pub mod q_learning;

use crate::env::{Action, Observation, DQN_INPUT_DIM};
use serde::{Deserialize, Serialize};

pub use double_q::DoubleQLearning;
pub use dqn::DoubleDqnAgent;
pub use q_learning::ClassicQLearning;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentKind {
    ClassicQ,
    DoubleQ,
    DoubleDqn,
}

impl AgentKind {
    pub const ALL: [AgentKind; 3] = [AgentKind::ClassicQ, AgentKind::DoubleQ, AgentKind::DoubleDqn];

    pub const fn title(self) -> &'static str {
        match self {
            AgentKind::ClassicQ => "Q-Table",
            AgentKind::DoubleQ => "Double Q",
            AgentKind::DoubleDqn => "Neural Net",
        }
    }

    pub const fn badge(self) -> &'static str {
        match self {
            AgentKind::ClassicQ => "Dasar",
            AgentKind::DoubleQ => "Ruang Aman",
            AgentKind::DoubleDqn => "Deep RL",
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            AgentKind::ClassicQ => "Tabel nilai aksi 11-bit yang transparan dan cepat dipahami.",
            AgentKind::DoubleQ => "Dua tabel nilai plus sensor ruang aman untuk menghindari jebakan ekor.",
            AgentKind::DoubleDqn => "Jaringan saraf tiruan dengan memori pengalaman dan target stabil.",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HyperParams {
    pub learning_rate: f64,
    pub discount_factor: f64,
    pub epsilon: f64,
    pub epsilon_decay: f64,
    pub epsilon_min: f64,
    pub batch_size: usize,
    pub target_sync_steps: usize,
}

impl HyperParams {
    pub fn default_for(kind: AgentKind) -> Self {
        match kind {
            AgentKind::ClassicQ => Self {
                learning_rate: 0.08,
                discount_factor: 0.90,
                epsilon: 1.0,
                epsilon_decay: 0.996,
                epsilon_min: 0.01,
                batch_size: 32,
                target_sync_steps: 200,
            },
            AgentKind::DoubleQ => Self {
                learning_rate: 0.10,
                discount_factor: 0.92,
                epsilon: 1.0,
                epsilon_decay: 0.996,
                epsilon_min: 0.01,
                batch_size: 32,
                target_sync_steps: 200,
            },
            AgentKind::DoubleDqn => Self {
                learning_rate: 0.0015,
                discount_factor: 0.92,
                epsilon: 1.0,
                epsilon_decay: 0.994,
                epsilon_min: 0.02,
                batch_size: 32,
                target_sync_steps: 200,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecisionInfo {
    pub action: Action,
    pub q_values: [f64; 3],
    pub was_exploration: bool,
    pub state_key: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct UpdateTelemetry {
    pub old_q: f64,
    pub new_q: f64,
    pub reward: f64,
    pub max_next_q: f64,
    pub td_error: f64,
    pub loss: Option<f64>,
    pub action: Action,
    pub done: bool,
    pub table_label: &'static str,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NeuralNetSnapshot {
    pub inputs: [f32; DQN_INPUT_DIM],
    pub hidden1: Vec<f32>,
    pub hidden2: Vec<f32>,
    pub outputs: [f32; 3],
    pub w1: Vec<f32>,
    pub w2: Vec<f32>,
    pub w3: Vec<f32>,
    pub replay_size: usize,
    pub replay_capacity: usize,
    pub grad_steps: u64,
    pub last_loss: f32,
    pub target_sync_progress: f32,
}

#[derive(Debug, Clone)]
pub struct AgentStats {
    pub states_visited: usize,
    pub states_capacity: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AnyAgent {
    ClassicQ(ClassicQLearning),
    DoubleQ(DoubleQLearning),
    DoubleDqn(DoubleDqnAgent),
}

impl AnyAgent {
    pub fn new(kind: AgentKind) -> Self {
        let params = HyperParams::default_for(kind);
        match kind {
            AgentKind::ClassicQ => AnyAgent::ClassicQ(ClassicQLearning::new(params)),
            AgentKind::DoubleQ => AnyAgent::DoubleQ(DoubleQLearning::new(params)),
            AgentKind::DoubleDqn => AnyAgent::DoubleDqn(DoubleDqnAgent::new(params)),
        }
    }

    pub fn kind(&self) -> AgentKind {
        match self {
            AnyAgent::ClassicQ(_) => AgentKind::ClassicQ,
            AnyAgent::DoubleQ(_) => AgentKind::DoubleQ,
            AnyAgent::DoubleDqn(_) => AgentKind::DoubleDqn,
        }
    }

    pub fn params(&self) -> &HyperParams {
        match self {
            AnyAgent::ClassicQ(a) => &a.params,
            AnyAgent::DoubleQ(a) => &a.params,
            AnyAgent::DoubleDqn(a) => &a.params,
        }
    }

    pub fn params_mut(&mut self) -> &mut HyperParams {
        match self {
            AnyAgent::ClassicQ(a) => &mut a.params,
            AnyAgent::DoubleQ(a) => &mut a.params,
            AnyAgent::DoubleDqn(a) => &mut a.params,
        }
    }

    pub fn select_action(&mut self, obs: &Observation, greedy: bool) -> DecisionInfo {
        match self {
            AnyAgent::ClassicQ(a) => a.select_action(obs, greedy),
            AnyAgent::DoubleQ(a) => a.select_action(obs, greedy),
            AnyAgent::DoubleDqn(a) => a.select_action(obs, greedy),
        }
    }

    pub fn eval_q(&self, obs: &Observation) -> [f64; 3] {
        match self {
            AnyAgent::ClassicQ(a) => a.eval_q(obs),
            AnyAgent::DoubleQ(a) => a.eval_q(obs),
            AnyAgent::DoubleDqn(a) => a.eval_q(obs),
        }
    }

    pub fn learn(
        &mut self,
        obs: &Observation,
        action: Action,
        reward: f64,
        next_obs: &Observation,
        done: bool,
    ) -> UpdateTelemetry {
        match self {
            AnyAgent::ClassicQ(a) => a.learn(obs, action, reward, next_obs, done),
            AnyAgent::DoubleQ(a) => a.learn(obs, action, reward, next_obs, done),
            AnyAgent::DoubleDqn(a) => a.learn(obs, action, reward, next_obs, done),
        }
    }

    pub fn decay_epsilon(&mut self) {
        let p = self.params_mut();
        if p.epsilon > p.epsilon_min {
            p.epsilon = (p.epsilon * p.epsilon_decay).max(p.epsilon_min);
        }
    }

    pub fn stats(&self) -> AgentStats {
        match self {
            AnyAgent::ClassicQ(a) => a.stats(),
            AnyAgent::DoubleQ(a) => a.stats(),
            AnyAgent::DoubleDqn(a) => a.stats(),
        }
    }

    pub fn neural_snapshot(&self, obs: &Observation) -> Option<NeuralNetSnapshot> {
        match self {
            AnyAgent::DoubleDqn(a) => Some(a.snapshot(obs)),
            _ => None,
        }
    }
}

/// Picks the argmax index among 3 Q-values with random tie-breaking.
pub fn argmax3_tie_break(q: [f64; 3]) -> usize {
    use rand::Rng;
    let max_val = q[0].max(q[1]).max(q[2]);
    let mut best = [0usize; 3];
    let mut count = 0usize;
    for (i, &val) in q.iter().enumerate() {
        if (val - max_val).abs() < 1e-12 {
            best[count] = i;
            count += 1;
        }
    }
    if count <= 1 {
        best[0]
    } else {
        best[rand::thread_rng().gen_range(0..count)]
    }
}
