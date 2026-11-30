use crate::agent::{
    argmax3_tie_break, AgentStats, DecisionInfo, HyperParams, NeuralNetSnapshot, UpdateTelemetry,
};
use crate::env::{Action, Observation, DQN_INPUT_DIM};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const H1_DIM: usize = 24;
pub const H2_DIM: usize = 16;
pub const OUT_DIM: usize = 3;
const REPLAY_CAPACITY: usize = 16_384;
const LEAKY_SLOPE: f32 = 0.01;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>, // row-major: [out_dim * in_dim]
    pub biases: Vec<f32>,  // [out_dim]

    // Adam optimizer moments
    #[serde(skip)]
    pub m_w: Vec<f32>,
    #[serde(skip)]
    pub v_w: Vec<f32>,
    #[serde(skip)]
    pub m_b: Vec<f32>,
    #[serde(skip)]
    pub v_b: Vec<f32>,
}

impl DenseLayer {
    pub fn new(in_dim: usize, out_dim: usize, he_scale: bool) -> Self {
        let mut rng = rand::thread_rng();
        let limit = if he_scale {
            (2.0 / in_dim as f32).sqrt()
        } else {
            (1.0 / in_dim as f32).sqrt()
        };
        let mut weights = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            weights.push(rng.gen_range(-limit..limit));
        }
        Self {
            in_dim,
            out_dim,
            weights,
            biases: vec![0.0; out_dim],
            m_w: vec![0.0; out_dim * in_dim],
            v_w: vec![0.0; out_dim * in_dim],
            m_b: vec![0.0; out_dim],
            v_b: vec![0.0; out_dim],
        }
    }

    pub fn ensure_optimizer_state(&mut self) {
        let wlen = self.out_dim * self.in_dim;
        if self.m_w.len() != wlen {
            self.m_w = vec![0.0; wlen];
            self.v_w = vec![0.0; wlen];
        }
        if self.m_b.len() != self.out_dim {
            self.m_b = vec![0.0; self.out_dim];
            self.v_b = vec![0.0; self.out_dim];
        }
    }

    #[inline]
    pub fn forward(&self, input: &[f32], out_pre: &mut [f32]) {
        for o in 0..self.out_dim {
            let mut sum = self.biases[o];
            let row = o * self.in_dim;
            for i in 0..self.in_dim {
                sum += self.weights[row + i] * input[i];
            }
            out_pre[o] = sum;
        }
    }

    pub fn adam_step(&mut self, grad_w: &[f32], grad_b: &[f32], lr: f32, t: u64) {
        self.ensure_optimizer_state();
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t_f = (t.max(1) as f32).min(1e6);
        let bc1 = 1.0 - beta1.powf(t_f);
        let bc2 = 1.0 - beta2.powf(t_f);

        for i in 0..self.weights.len() {
            let g = grad_w[i].clamp(-2.0, 2.0);
            self.m_w[i] = beta1 * self.m_w[i] + (1.0 - beta1) * g;
            self.v_w[i] = beta2 * self.v_w[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_w[i] / bc1;
            let v_hat = self.v_w[i] / bc2;
            self.weights[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }

        for i in 0..self.biases.len() {
            let g = grad_b[i].clamp(-2.0, 2.0);
            self.m_b[i] = beta1 * self.m_b[i] + (1.0 - beta1) * g;
            self.v_b[i] = beta2 * self.v_b[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_b[i] / bc1;
            let v_hat = self.v_b[i] / bc2;
            self.biases[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mlp {
    pub l1: DenseLayer,
    pub l2: DenseLayer,
    pub l3: DenseLayer,
}

pub struct ForwardCache {
    pub z1: [f32; H1_DIM],
    pub a1: [f32; H1_DIM],
    pub z2: [f32; H2_DIM],
    pub a2: [f32; H2_DIM],
    pub out: [f32; OUT_DIM],
}

impl Mlp {
    pub fn new() -> Self {
        Self {
            l1: DenseLayer::new(DQN_INPUT_DIM, H1_DIM, true),
            l2: DenseLayer::new(H1_DIM, H2_DIM, true),
            l3: DenseLayer::new(H2_DIM, OUT_DIM, false),
        }
    }

    #[inline]
    fn leaky_relu(x: f32) -> f32 {
        if x > 0.0 {
            x
        } else {
            LEAKY_SLOPE * x
        }
    }

    #[inline]
    fn leaky_relu_deriv(z: f32) -> f32 {
        if z > 0.0 {
            1.0
        } else {
            LEAKY_SLOPE
        }
    }

    pub fn forward(&self, x: &[f32; DQN_INPUT_DIM]) -> ForwardCache {
        let mut z1 = [0.0_f32; H1_DIM];
        let mut a1 = [0.0_f32; H1_DIM];
        self.l1.forward(x, &mut z1);
        for i in 0..H1_DIM {
            a1[i] = Self::leaky_relu(z1[i]);
        }

        let mut z2 = [0.0_f32; H2_DIM];
        let mut a2 = [0.0_f32; H2_DIM];
        self.l2.forward(&a1, &mut z2);
        for i in 0..H2_DIM {
            a2[i] = Self::leaky_relu(z2[i]);
        }

        let mut out = [0.0_f32; OUT_DIM];
        self.l3.forward(&a2, &mut out);

        ForwardCache {
            z1,
            a1,
            z2,
            a2,
            out,
        }
    }

    pub fn predict(&self, x: &[f32; DQN_INPUT_DIM]) -> [f32; OUT_DIM] {
        self.forward(x).out
    }

    pub fn copy_weights_from(&mut self, other: &Mlp) {
        self.l1.weights.copy_from_slice(&other.l1.weights);
        self.l1.biases.copy_from_slice(&other.l1.biases);
        self.l2.weights.copy_from_slice(&other.l2.weights);
        self.l2.biases.copy_from_slice(&other.l2.biases);
        self.l3.weights.copy_from_slice(&other.l3.weights);
        self.l3.biases.copy_from_slice(&other.l3.biases);
    }
}

#[derive(Debug, Clone, Copy)]
struct Transition {
    state: [f32; DQN_INPUT_DIM],
    action: u8,
    reward: f32,
    next_state: [f32; DQN_INPUT_DIM],
    done: bool,
}

/// 100% Pure Rust Double DQN Agent with Experience Replay, Target Network, Huber Loss, and Adam.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoubleDqnAgent {
    pub params: HyperParams,
    pub online: Mlp,
    pub target: Mlp,
    pub grad_steps: u64,
    pub env_steps: u64,
    pub last_loss: f32,

    #[serde(skip)]
    replay: Vec<Transition>,
    #[serde(skip)]
    replay_cursor: usize,
}

impl DoubleDqnAgent {
    pub fn new(params: HyperParams) -> Self {
        let online = Mlp::new();
        let target = online.clone();
        Self {
            params,
            online,
            target,
            grad_steps: 0,
            env_steps: 0,
            last_loss: 0.0,
            replay: Vec::with_capacity(REPLAY_CAPACITY),
            replay_cursor: 0,
        }
    }

    fn push_transition(&mut self, tr: Transition) {
        if self.replay.len() < REPLAY_CAPACITY {
            self.replay.push(tr);
        } else {
            self.replay[self.replay_cursor] = tr;
            self.replay_cursor = (self.replay_cursor + 1) % REPLAY_CAPACITY;
        }
    }

    pub fn eval_q(&self, obs: &Observation) -> [f64; 3] {
        let q = self.online.predict(&obs.dqn_features);
        [q[0] as f64, q[1] as f64, q[2] as f64]
    }

    pub fn select_action(&mut self, obs: &Observation, greedy: bool) -> DecisionInfo {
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
            state_key: obs.smart_bits as usize,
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
        let s = obs.dqn_features;
        let s_next = next_obs.dqn_features;
        let a = action.as_index();

        let q_before = self.online.predict(&s);
        let old_q = q_before[a] as f64;

        let max_next_q = if done {
            0.0
        } else {
            let next_online = self.online.predict(&s_next);
            let best_a = argmax3_tie_break([
                next_online[0] as f64,
                next_online[1] as f64,
                next_online[2] as f64,
            ]);
            self.target.predict(&s_next)[best_a] as f64
        };

        self.push_transition(Transition {
            state: s,
            action: a as u8,
            reward: reward as f32,
            next_state: s_next,
            done,
        });
        self.env_steps += 1;

        let batch_size = self.params.batch_size.clamp(8, 128);
        let mut loss_val = None;

        // Train every 2 env steps once replay buffer has enough samples
        if self.replay.len() >= batch_size && (self.env_steps % 2 == 0 || done) {
            let batch_loss = self.train_batch(batch_size);
            self.last_loss = batch_loss;
            loss_val = Some(batch_loss as f64);

            let sync_every = self.params.target_sync_steps.max(20) as u64;
            if self.grad_steps % sync_every == 0 {
                self.target.copy_weights_from(&self.online);
            }
        }

        let new_q = self.online.predict(&s)[a] as f64;
        let target_q = reward + self.params.discount_factor * max_next_q;
        let td_error = target_q - old_q;

        UpdateTelemetry {
            old_q,
            new_q,
            reward,
            max_next_q,
            td_error,
            loss: loss_val.or(Some(self.last_loss as f64)),
            action,
            done,
            table_label: "Double DQN (Online → Target)",
        }
    }

    fn train_batch(&mut self, batch_size: usize) -> f32 {
        let mut gw1 = vec![0.0_f32; H1_DIM * DQN_INPUT_DIM];
        let mut gb1 = vec![0.0_f32; H1_DIM];
        let mut gw2 = vec![0.0_f32; H2_DIM * H1_DIM];
        let mut gb2 = vec![0.0_f32; H2_DIM];
        let mut gw3 = vec![0.0_f32; OUT_DIM * H2_DIM];
        let mut gb3 = vec![0.0_f32; OUT_DIM];

        let mut rng = rand::thread_rng();
        let gamma = self.params.discount_factor as f32;
        let inv_batch = 1.0 / batch_size as f32;
        let mut total_loss = 0.0_f32;

        for _ in 0..batch_size {
            let tr = self.replay[rng.gen_range(0..self.replay.len())];
            let cache = self.online.forward(&tr.state);
            let a = tr.action as usize;
            let pred = cache.out[a];

            let target_val = if tr.done {
                tr.reward
            } else {
                // Double DQN: choose action with online net, evaluate with target net
                let next_online = self.online.predict(&tr.next_state);
                let mut best_a = 0usize;
                if next_online[1] > next_online[best_a] {
                    best_a = 1;
                }
                if next_online[2] > next_online[best_a] {
                    best_a = 2;
                }
                let next_target = self.target.predict(&tr.next_state);
                tr.reward + gamma * next_target[best_a]
            };

            let diff = pred - target_val;
            // Huber loss (delta = 1.0)
            let abs_d = diff.abs();
            let (sample_loss, d_out_a) = if abs_d <= 1.0 {
                (0.5 * diff * diff, diff)
            } else {
                (abs_d - 0.5, diff.signum())
            };
            total_loss += sample_loss;

            // Backprop layer 3
            let mut d_a2 = [0.0_f32; H2_DIM];
            let d3 = d_out_a * inv_batch;
            gb3[a] += d3;
            let row3 = a * H2_DIM;
            for j in 0..H2_DIM {
                gw3[row3 + j] += d3 * cache.a2[j];
                d_a2[j] = self.online.l3.weights[row3 + j] * d3;
            }

            // Backprop layer 2
            let mut d_a1 = [0.0_f32; H1_DIM];
            for o in 0..H2_DIM {
                let d2 = d_a2[o] * Mlp::leaky_relu_deriv(cache.z2[o]);
                gb2[o] += d2;
                let row2 = o * H1_DIM;
                for j in 0..H1_DIM {
                    gw2[row2 + j] += d2 * cache.a1[j];
                    d_a1[j] += self.online.l2.weights[row2 + j] * d2;
                }
            }

            // Backprop layer 1
            for o in 0..H1_DIM {
                let d1 = d_a1[o] * Mlp::leaky_relu_deriv(cache.z1[o]);
                gb1[o] += d1;
                let row1 = o * DQN_INPUT_DIM;
                for j in 0..DQN_INPUT_DIM {
                    gw1[row1 + j] += d1 * tr.state[j];
                }
            }
        }

        self.grad_steps += 1;
        let lr = self.params.learning_rate as f32;
        self.online.l1.adam_step(&gw1, &gb1, lr, self.grad_steps);
        self.online.l2.adam_step(&gw2, &gb2, lr, self.grad_steps);
        self.online.l3.adam_step(&gw3, &gb3, lr, self.grad_steps);

        total_loss * inv_batch
    }

    pub fn snapshot(&self, obs: &Observation) -> NeuralNetSnapshot {
        let cache = self.online.forward(&obs.dqn_features);
        let sync_every = self.params.target_sync_steps.max(20) as u64;
        let progress = (self.grad_steps % sync_every) as f32 / sync_every as f32;
        NeuralNetSnapshot {
            inputs: obs.dqn_features,
            hidden1: cache.a1.to_vec(),
            hidden2: cache.a2.to_vec(),
            outputs: cache.out,
            w1: self.online.l1.weights.clone(),
            w2: self.online.l2.weights.clone(),
            w3: self.online.l3.weights.clone(),
            replay_size: self.replay.len(),
            replay_capacity: REPLAY_CAPACITY,
            grad_steps: self.grad_steps,
            last_loss: self.last_loss,
            target_sync_progress: progress,
        }
    }

    pub fn stats(&self) -> AgentStats {
        AgentStats {
            states_visited: self.replay.len(),
            states_capacity: REPLAY_CAPACITY,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentKind;
    use crate::env::{RewardConfig, SnakeEnv};

    #[test]
    fn dqn_trains_and_reduces_or_stays_finite() {
        let mut env = SnakeEnv::new(16, 12, RewardConfig::default());
        let mut agent = DoubleDqnAgent::new(HyperParams::default_for(AgentKind::DoubleDqn));
        let mut obs = env.reset();
        for _ in 0..120 {
            let dec = agent.select_action(&obs, false);
            let out = env.step(dec.action);
            let tel = agent.learn(&obs, dec.action, out.reward, &out.next_obs, out.done);
            assert!(tel.old_q.is_finite());
            assert!(tel.new_q.is_finite());
            if out.done {
                obs = env.reset();
            } else {
                obs = out.next_obs;
            }
        }
        assert!(agent.grad_steps > 0);
        assert!(agent.last_loss.is_finite());
    }
}
