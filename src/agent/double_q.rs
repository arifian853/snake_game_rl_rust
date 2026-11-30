use crate::agent::{argmax3_tie_break, AgentStats, DecisionInfo, HyperParams, UpdateTelemetry};
use crate::env::{Action, Observation};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const SMART_STATE_SPACE: usize = 1 << 14; // 16384 states (11-bit + 3 flood-fill trap bits)

/// Double Q-Learning (van Hasselt, 2010) with 14-bit Flood-Fill-aware state space.
/// Uses two independent Q-tables (Q_A and Q_B) to eliminate maximization bias.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoubleQLearning {
    pub params: HyperParams,
    pub q_a: Vec<[f64; 3]>,
    pub q_b: Vec<[f64; 3]>,
    pub visited: Vec<bool>,
    pub visited_count: usize,
    pub updates: u64,
}

impl DoubleQLearning {
    pub fn new(params: HyperParams) -> Self {
        Self {
            params,
            q_a: vec![[0.0; 3]; SMART_STATE_SPACE],
            q_b: vec![[0.0; 3]; SMART_STATE_SPACE],
            visited: vec![false; SMART_STATE_SPACE],
            visited_count: 0,
            updates: 0,
        }
    }

    #[inline]
    pub fn eval_q(&self, obs: &Observation) -> [f64; 3] {
        let s = obs.smart_bits as usize;
        let a = self.q_a[s];
        let b = self.q_b[s];
        [
            0.5 * (a[0] + b[0]),
            0.5 * (a[1] + b[1]),
            0.5 * (a[2] + b[2]),
        ]
    }

    pub fn select_action(&mut self, obs: &Observation, greedy: bool) -> DecisionInfo {
        let key = obs.smart_bits as usize;
        let q_values = self.eval_q(obs);
        let mut rng = rand::thread_rng();
        let was_exploration = !greedy && rng.gen_range(0.0_f64..1.0) < self.params.epsilon;

        let action_idx = if was_exploration {
            rng.gen_range(0..3)
        } else {
            argmax3_tie_break(q_values)
        };

        DecisionInfo {
            action: Action::from_index(action_idx),
            q_values,
            was_exploration,
            state_key: key,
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
        let s = obs.smart_bits as usize;
        let s_next = next_obs.smart_bits as usize;
        let a = action.as_index();

        if !self.visited[s] {
            self.visited[s] = true;
            self.visited_count += 1;
        }

        let update_a = rand::thread_rng().gen_bool(0.5);
        let (old_q, max_next_q, new_q, td_error, table_label) = if update_a {
            let old = self.q_a[s][a];
            let next_val = if done {
                0.0
            } else {
                let best_next_a = argmax3_tie_break(self.q_a[s_next]);
                self.q_b[s_next][best_next_a]
            };
            let td = reward + self.params.discount_factor * next_val - old;
            let updated = old + self.params.learning_rate * td;
            self.q_a[s][a] = updated;
            (old, next_val, updated, td, "Double-Q (Q_A ← Q_B)")
        } else {
            let old = self.q_b[s][a];
            let next_val = if done {
                0.0
            } else {
                let best_next_a = argmax3_tie_break(self.q_b[s_next]);
                self.q_a[s_next][best_next_a]
            };
            let td = reward + self.params.discount_factor * next_val - old;
            let updated = old + self.params.learning_rate * td;
            self.q_b[s][a] = updated;
            (old, next_val, updated, td, "Double-Q (Q_B ← Q_A)")
        };

        self.updates += 1;

        UpdateTelemetry {
            old_q,
            new_q,
            reward,
            max_next_q,
            td_error,
            loss: Some(td_error * td_error),
            action,
            done,
            table_label,
        }
    }

    pub fn stats(&self) -> AgentStats {
        AgentStats {
            states_visited: self.visited_count,
            states_capacity: SMART_STATE_SPACE,
        }
    }
}
