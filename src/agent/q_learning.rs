use crate::agent::{argmax3_tie_break, AgentStats, DecisionInfo, HyperParams, UpdateTelemetry};
use crate::env::{Action, Observation};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const CLASSIC_STATE_SPACE: usize = 1 << 11; // 2048 states

/// Classic 11-bit Tabular Q-Learning agent (faithful Rust rewrite of `q_learning_agent.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassicQLearning {
    pub params: HyperParams,
    pub q_table: Vec<[f64; 3]>,
    pub visited: Vec<bool>,
    pub visited_count: usize,
    pub updates: u64,
}

impl ClassicQLearning {
    pub fn new(params: HyperParams) -> Self {
        Self {
            params,
            q_table: vec![[0.0; 3]; CLASSIC_STATE_SPACE],
            visited: vec![false; CLASSIC_STATE_SPACE],
            visited_count: 0,
            updates: 0,
        }
    }

    #[inline]
    pub fn eval_q(&self, obs: &Observation) -> [f64; 3] {
        self.q_table[obs.classic_bits as usize]
    }

    pub fn select_action(&mut self, obs: &Observation, greedy: bool) -> DecisionInfo {
        let key = obs.classic_bits as usize;
        let q_values = self.q_table[key];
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
        let s = obs.classic_bits as usize;
        let s_next = next_obs.classic_bits as usize;
        let a = action.as_index();

        if !self.visited[s] {
            self.visited[s] = true;
            self.visited_count += 1;
        }

        let old_q = self.q_table[s][a];
        let max_next_q = if done {
            0.0
        } else {
            let nq = self.q_table[s_next];
            nq[0].max(nq[1]).max(nq[2])
        };

        let target = reward + self.params.discount_factor * max_next_q;
        let td_error = target - old_q;
        let new_q = old_q + self.params.learning_rate * td_error;

        self.q_table[s][a] = new_q;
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
            table_label: "Q-Table (11-bit)",
        }
    }

    pub fn stats(&self) -> AgentStats {
        AgentStats {
            states_visited: self.visited_count,
            states_capacity: CLASSIC_STATE_SPACE,
        }
    }
}
