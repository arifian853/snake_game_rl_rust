use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const DQN_INPUT_DIM: usize = 16;

pub const DQN_INPUT_LABELS: [&str; DQN_INPUT_DIM] = [
    "Dng ↑", "Dng →", "Dng ←", "Dir L", "Dir R", "Dir U", "Dir D", "Food L", "Food R", "Food U",
    "Food D", "Spc ↑", "Spc →", "Spc ←", "ΔFood X", "ΔFood Y",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScenarioKind {
    Classic,
    Compact,
    Wide,
    Obstacles,
}

impl ScenarioKind {
    #[allow(dead_code)]
    pub const ALL: [ScenarioKind; 4] = [
        ScenarioKind::Classic,
        ScenarioKind::Compact,
        ScenarioKind::Wide,
        ScenarioKind::Obstacles,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            ScenarioKind::Classic => "Classic",
            ScenarioKind::Compact => "Compact",
            ScenarioKind::Wide => "Wide",
            ScenarioKind::Obstacles => "Obstacles",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            ScenarioKind::Classic => "24×18 · Seimbang untuk belajar",
            ScenarioKind::Compact => "14×14 · Ruang sempit & cepat",
            ScenarioKind::Wide => "32×24 · Arena luas klasik",
            ScenarioKind::Obstacles => "24×18 · Pilar rintangan di tengah",
        }
    }

    pub const fn dimensions(self) -> (i32, i32) {
        match self {
            ScenarioKind::Classic => (24, 18),
            ScenarioKind::Compact => (14, 14),
            ScenarioKind::Wide => (32, 24),
            ScenarioKind::Obstacles => (24, 18),
        }
    }

    pub fn build_obstacles(self) -> Vec<Point> {
        match self {
            ScenarioKind::Obstacles => {
                // Four calm, symmetric stone pillars keeping center spawn lane open
                let mut pts = Vec::new();
                for (bx, by) in [(5, 4), (17, 4), (5, 12), (17, 12)] {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            pts.push(Point::new(bx + dx, by + dy));
                        }
                    }
                }
                pts
            }
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    #[inline]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn step(self, dir: Direction) -> Self {
        let (dx, dy) = dir.delta();
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Direction {
    Right = 0,
    Down = 1,
    Left = 2,
    Up = 3,
}

impl Direction {
    #[inline]
    pub const fn delta(self) -> (i32, i32) {
        match self {
            Direction::Right => (1, 0),
            Direction::Down => (0, 1),
            Direction::Left => (-1, 0),
            Direction::Up => (0, -1),
        }
    }

    #[inline]
    pub const fn turn_right(self) -> Self {
        match self {
            Direction::Right => Direction::Down,
            Direction::Down => Direction::Left,
            Direction::Left => Direction::Up,
            Direction::Up => Direction::Right,
        }
    }

    #[inline]
    pub const fn turn_left(self) -> Self {
        match self {
            Direction::Right => Direction::Up,
            Direction::Up => Direction::Left,
            Direction::Left => Direction::Down,
            Direction::Down => Direction::Right,
        }
    }

    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Direction::Right => Direction::Left,
            Direction::Left => Direction::Right,
            Direction::Up => Direction::Down,
            Direction::Down => Direction::Up,
        }
    }

    #[inline]
    pub fn apply(self, action: Action) -> Self {
        match action {
            Action::Straight => self,
            Action::TurnRight => self.turn_right(),
            Action::TurnLeft => self.turn_left(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    Straight = 0,
    TurnRight = 1,
    TurnLeft = 2,
}

impl Action {
    pub const ALL: [Action; 3] = [Action::Straight, Action::TurnRight, Action::TurnLeft];

    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Action::TurnRight,
            2 => Action::TurnLeft,
            _ => Action::Straight,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Action::Straight => "Lurus",
            Action::TurnRight => "Kanan",
            Action::TurnLeft => "Kiri",
        }
    }

    #[inline]
    pub const fn short_label(self) -> &'static str {
        match self {
            Action::Straight => "Lurus",
            Action::TurnRight => "Kanan",
            Action::TurnLeft => "Kiri",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeathReason {
    WallCollision,
    SelfCollision,
    Starvation,
    Victory,
}

impl DeathReason {
    pub const fn label(self) -> &'static str {
        match self {
            DeathReason::WallCollision => "Menabrak Dinding",
            DeathReason::SelfCollision => "Menabrak Badan Sendiri",
            DeathReason::Starvation => "Kehabisan Langkah",
            DeathReason::Victory => "Arena Penuh",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RewardConfig {
    pub food_reward: f64,
    pub death_penalty: f64,
    pub step_penalty: f64,
    pub distance_shaping: f64,
    pub max_steps_per_len: usize,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            food_reward: 10.0,
            death_penalty: -10.0,
            step_penalty: 0.0,
            distance_shaping: 0.15,
            max_steps_per_len: 100,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Observation {
    pub classic_bits: u16,
    pub smart_bits: u16,
    pub dqn_features: [f32; DQN_INPUT_DIM],
    pub probe_straight: Point,
    pub probe_right: Point,
    pub probe_left: Point,
    pub danger_straight: bool,
    pub danger_right: bool,
    pub danger_left: bool,
    pub space_straight: f32,
    pub space_right: f32,
    pub space_left: f32,
    pub trap_straight: bool,
    pub trap_right: bool,
    pub trap_left: bool,
}

#[derive(Debug, Clone)]
pub struct StepOutcome {
    pub next_obs: Observation,
    pub reward: f64,
    pub done: bool,
    pub ate_food: bool,
    pub death_reason: Option<DeathReason>,
}

#[derive(Debug, Clone)]
pub struct SnakeEnv {
    pub scenario: ScenarioKind,
    pub width: i32,
    pub height: i32,
    pub rewards: RewardConfig,

    pub obstacles: Vec<Point>,
    obstacle_mask: Vec<bool>,

    pub snake: VecDeque<Point>,
    pub direction: Direction,
    pub food: Point,
    pub score: u32,
    pub steps_since_food: usize,
    pub total_steps: usize,
    pub game_over: bool,
    pub death_reason: Option<DeathReason>,

    occupancy: Vec<bool>,
    visit_stamp: Vec<u32>,
    current_stamp: u32,
    bfs_queue: VecDeque<Point>,
}

impl SnakeEnv {
    pub fn from_scenario(scenario: ScenarioKind, rewards: RewardConfig) -> Self {
        let (width, height) = scenario.dimensions();
        let cells = (width * height) as usize;
        let obstacles = scenario.build_obstacles();
        let mut obstacle_mask = vec![false; cells];
        for &pt in &obstacles {
            if pt.x >= 0 && pt.x < width && pt.y >= 0 && pt.y < height {
                obstacle_mask[(pt.y * width + pt.x) as usize] = true;
            }
        }

        let mut env = Self {
            scenario,
            width,
            height,
            rewards,
            obstacles,
            obstacle_mask,
            snake: VecDeque::with_capacity(cells),
            direction: Direction::Right,
            food: Point::new(0, 0),
            score: 0,
            steps_since_food: 0,
            total_steps: 0,
            game_over: false,
            death_reason: None,
            occupancy: vec![false; cells],
            visit_stamp: vec![0; cells],
            current_stamp: 0,
            bfs_queue: VecDeque::with_capacity(64),
        };
        env.reset();
        env
    }

    #[cfg(test)]
    pub fn new(width: i32, height: i32, rewards: RewardConfig) -> Self {
        let cells = (width * height) as usize;
        let mut env = Self {
            scenario: ScenarioKind::Classic,
            width,
            height,
            rewards,
            obstacles: Vec::new(),
            obstacle_mask: vec![false; cells],
            snake: VecDeque::with_capacity(cells),
            direction: Direction::Right,
            food: Point::new(0, 0),
            score: 0,
            steps_since_food: 0,
            total_steps: 0,
            game_over: false,
            death_reason: None,
            occupancy: vec![false; cells],
            visit_stamp: vec![0; cells],
            current_stamp: 0,
            bfs_queue: VecDeque::with_capacity(64),
        };
        env.reset();
        env
    }

    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        self.scenario = scenario;
        let (w, h) = scenario.dimensions();
        self.width = w;
        self.height = h;
        let cells = (w * h) as usize;
        self.obstacles = scenario.build_obstacles();
        self.obstacle_mask = vec![false; cells];
        for &pt in &self.obstacles {
            if self.is_in_bounds(pt) {
                let id = self.idx(pt);
                self.obstacle_mask[id] = true;
            }
        }
        self.occupancy = vec![false; cells];
        self.visit_stamp = vec![0; cells];
        self.current_stamp = 0;
        self.reset();
    }

    #[inline]
    fn idx(&self, pt: Point) -> usize {
        (pt.y * self.width + pt.x) as usize
    }

    #[inline]
    pub fn is_in_bounds(&self, pt: Point) -> bool {
        pt.x >= 0 && pt.x < self.width && pt.y >= 0 && pt.y < self.height
    }

    #[inline]
    pub fn is_obstacle(&self, pt: Point) -> bool {
        self.is_in_bounds(pt) && self.obstacle_mask[self.idx(pt)]
    }

    #[inline]
    pub fn head(&self) -> Point {
        *self.snake.front().expect("snake must have a head")
    }

    pub fn reset(&mut self) -> Observation {
        self.snake.clear();
        self.occupancy.fill(false);

        self.direction = Direction::Right;
        let cx = self.width / 2;
        let cy = self.height / 2;
        for i in 0..3 {
            let pt = Point::new(cx - i, cy);
            self.snake.push_back(pt);
            let id = self.idx(pt);
            self.occupancy[id] = true;
        }

        self.score = 0;
        self.steps_since_food = 0;
        self.total_steps = 0;
        self.game_over = false;
        self.death_reason = None;
        self.place_food();
        self.observe()
    }

    fn playable_cells(&self) -> usize {
        (self.width * self.height) as usize - self.obstacles.len()
    }

    fn place_food(&mut self) {
        if self.snake.len() >= self.playable_cells() {
            return;
        }
        let mut rng = rand::thread_rng();
        for _ in 0..64 {
            let x = rng.gen_range(0..self.width);
            let y = rng.gen_range(0..self.height);
            let pt = Point::new(x, y);
            let id = self.idx(pt);
            if !self.occupancy[id] && !self.obstacle_mask[id] {
                self.food = pt;
                return;
            }
        }
        let mut empty = Vec::new();
        for y in 0..self.height {
            for x in 0..self.width {
                let pt = Point::new(x, y);
                let id = self.idx(pt);
                if !self.occupancy[id] && !self.obstacle_mask[id] {
                    empty.push(pt);
                }
            }
        }
        if !empty.is_empty() {
            self.food = empty[rng.gen_range(0..empty.len())];
        }
    }

    #[inline]
    pub fn is_collision(&self, pt: Point) -> bool {
        if !self.is_in_bounds(pt) {
            return true;
        }
        let id = self.idx(pt);
        if self.obstacle_mask[id] {
            return true;
        }
        if !self.occupancy[id] {
            return false;
        }
        if let Some(&tail) = self.snake.back() {
            if pt == tail && pt != self.food {
                return false;
            }
        }
        true
    }

    fn reachable_space_ratio(&mut self, start: Point, cap: usize) -> (usize, f32) {
        if self.is_collision(start) {
            return (0, 0.0);
        }

        self.current_stamp = self.current_stamp.wrapping_add(1);
        if self.current_stamp == 0 {
            self.visit_stamp.fill(0);
            self.current_stamp = 1;
        }
        let stamp = self.current_stamp;

        self.bfs_queue.clear();
        self.bfs_queue.push_back(start);
        let start_idx = self.idx(start);
        self.visit_stamp[start_idx] = stamp;

        let mut count = 0usize;
        let dirs = [
            Direction::Right,
            Direction::Down,
            Direction::Left,
            Direction::Up,
        ];

        while let Some(curr) = self.bfs_queue.pop_front() {
            count += 1;
            if count >= cap {
                break;
            }
            for d in dirs {
                let nxt = curr.step(d);
                if !self.is_in_bounds(nxt) {
                    continue;
                }
                let nid = self.idx(nxt);
                if self.visit_stamp[nid] == stamp || self.obstacle_mask[nid] {
                    continue;
                }
                if self.occupancy[nid] && self.snake.back().copied() != Some(nxt) {
                    continue;
                }
                self.visit_stamp[nid] = stamp;
                self.bfs_queue.push_back(nxt);
            }
        }

        (count, (count as f32 / cap as f32).clamp(0.0, 1.0))
    }

    pub fn observe(&mut self) -> Observation {
        let head = self.head();
        let dir = self.direction;

        let probe_straight = head.step(dir);
        let probe_right = head.step(dir.turn_right());
        let probe_left = head.step(dir.turn_left());

        let danger_straight = self.is_collision(probe_straight);
        let danger_right = self.is_collision(probe_right);
        let danger_left = self.is_collision(probe_left);

        let dir_l = dir == Direction::Left;
        let dir_r = dir == Direction::Right;
        let dir_u = dir == Direction::Up;
        let dir_d = dir == Direction::Down;

        let food_l = self.food.x < head.x;
        let food_r = self.food.x > head.x;
        let food_u = self.food.y < head.y;
        let food_d = self.food.y > head.y;

        let cap = self.snake.len().clamp(10, 40);
        let (cnt_s, space_straight) = self.reachable_space_ratio(probe_straight, cap);
        let (cnt_r, space_right) = self.reachable_space_ratio(probe_right, cap);
        let (cnt_l, space_left) = self.reachable_space_ratio(probe_left, cap);

        let trap_threshold = (self.snake.len() / 2).clamp(3, cap - 1);
        let trap_straight = !danger_straight && cnt_s < trap_threshold;
        let trap_right = !danger_right && cnt_r < trap_threshold;
        let trap_left = !danger_left && cnt_l < trap_threshold;

        let mut classic_bits: u16 = 0;
        if danger_straight {
            classic_bits |= 1 << 0;
        }
        if danger_right {
            classic_bits |= 1 << 1;
        }
        if danger_left {
            classic_bits |= 1 << 2;
        }
        if dir_l {
            classic_bits |= 1 << 3;
        }
        if dir_r {
            classic_bits |= 1 << 4;
        }
        if dir_u {
            classic_bits |= 1 << 5;
        }
        if dir_d {
            classic_bits |= 1 << 6;
        }
        if food_l {
            classic_bits |= 1 << 7;
        }
        if food_r {
            classic_bits |= 1 << 8;
        }
        if food_u {
            classic_bits |= 1 << 9;
        }
        if food_d {
            classic_bits |= 1 << 10;
        }

        let mut smart_bits = classic_bits;
        if trap_straight {
            smart_bits |= 1 << 11;
        }
        if trap_right {
            smart_bits |= 1 << 12;
        }
        if trap_left {
            smart_bits |= 1 << 13;
        }

        let dx_norm = (self.food.x - head.x) as f32 / self.width.max(1) as f32;
        let dy_norm = (self.food.y - head.y) as f32 / self.height.max(1) as f32;

        let dqn_features = [
            if danger_straight { 1.0 } else { 0.0 },
            if danger_right { 1.0 } else { 0.0 },
            if danger_left { 1.0 } else { 0.0 },
            if dir_l { 1.0 } else { 0.0 },
            if dir_r { 1.0 } else { 0.0 },
            if dir_u { 1.0 } else { 0.0 },
            if dir_d { 1.0 } else { 0.0 },
            if food_l { 1.0 } else { 0.0 },
            if food_r { 1.0 } else { 0.0 },
            if food_u { 1.0 } else { 0.0 },
            if food_d { 1.0 } else { 0.0 },
            space_straight,
            space_right,
            space_left,
            dx_norm,
            dy_norm,
        ];

        Observation {
            classic_bits,
            smart_bits,
            dqn_features,
            probe_straight,
            probe_right,
            probe_left,
            danger_straight,
            danger_right,
            danger_left,
            space_straight,
            space_right,
            space_left,
            trap_straight,
            trap_right,
            trap_left,
        }
    }

    pub fn direction_to_action(&self, desired: Direction) -> Action {
        if desired == self.direction.turn_right() {
            Action::TurnRight
        } else if desired == self.direction.turn_left() {
            Action::TurnLeft
        } else {
            Action::Straight
        }
    }

    pub fn step(&mut self, action: Action) -> StepOutcome {
        if self.game_over {
            let obs = self.observe();
            return StepOutcome {
                next_obs: obs,
                reward: 0.0,
                done: true,
                ate_food: false,
                death_reason: self.death_reason,
            };
        }

        self.steps_since_food += 1;
        self.total_steps += 1;

        let old_head = self.head();
        let old_dist = (self.food.x - old_head.x).abs() + (self.food.y - old_head.y).abs();

        self.direction = self.direction.apply(action);
        let new_head = old_head.step(self.direction);

        if !self.is_in_bounds(new_head) || self.is_obstacle(new_head) {
            self.game_over = true;
            self.death_reason = Some(DeathReason::WallCollision);
            let obs = self.observe();
            return StepOutcome {
                next_obs: obs,
                reward: self.rewards.death_penalty,
                done: true,
                ate_food: false,
                death_reason: self.death_reason,
            };
        }

        let will_eat = new_head == self.food;

        let popped_tail = if !will_eat {
            if let Some(tail) = self.snake.pop_back() {
                let tid = self.idx(tail);
                self.occupancy[tid] = false;
                Some(tail)
            } else {
                None
            }
        } else {
            None
        };

        let new_head_idx = self.idx(new_head);
        if self.occupancy[new_head_idx] {
            if let Some(tail) = popped_tail {
                let tid = self.idx(tail);
                self.occupancy[tid] = true;
                self.snake.push_back(tail);
            }
            self.game_over = true;
            self.death_reason = Some(DeathReason::SelfCollision);
            let obs = self.observe();
            return StepOutcome {
                next_obs: obs,
                reward: self.rewards.death_penalty,
                done: true,
                ate_food: false,
                death_reason: self.death_reason,
            };
        }

        self.snake.push_front(new_head);
        self.occupancy[new_head_idx] = true;

        let max_steps = self.rewards.max_steps_per_len * self.snake.len();
        if !will_eat && self.steps_since_food > max_steps {
            self.game_over = true;
            self.death_reason = Some(DeathReason::Starvation);
            let obs = self.observe();
            return StepOutcome {
                next_obs: obs,
                reward: self.rewards.death_penalty,
                done: true,
                ate_food: false,
                death_reason: self.death_reason,
            };
        }

        let mut reward = self.rewards.step_penalty;

        if will_eat {
            self.score += 1;
            self.steps_since_food = 0;
            reward += self.rewards.food_reward;

            if self.snake.len() >= self.playable_cells() {
                self.game_over = true;
                self.death_reason = Some(DeathReason::Victory);
                let obs = self.observe();
                return StepOutcome {
                    next_obs: obs,
                    reward: reward + self.rewards.food_reward * 2.0,
                    done: true,
                    ate_food: true,
                    death_reason: self.death_reason,
                };
            }
            self.place_food();
        } else if self.rewards.distance_shaping > 0.0 {
            let new_dist = (self.food.x - new_head.x).abs() + (self.food.y - new_head.y).abs();
            if new_dist < old_dist {
                reward += self.rewards.distance_shaping;
            } else {
                reward -= self.rewards.distance_shaping;
            }
        }

        let obs = self.observe();
        StepOutcome {
            next_obs: obs,
            reward,
            done: false,
            ate_food: will_eat,
            death_reason: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_initializes_and_moves() {
        let mut env = SnakeEnv::new(20, 15, RewardConfig::default());
        assert_eq!(env.snake.len(), 3);
        let head0 = env.head();
        let out = env.step(Action::Straight);
        assert!(!out.done);
        assert_eq!(env.head(), Point::new(head0.x + 1, head0.y));
    }

    #[test]
    fn env_wall_collision_gives_death_penalty() {
        let mut env = SnakeEnv::new(10, 10, RewardConfig::default());
        let mut died = false;
        for _ in 0..20 {
            let out = env.step(Action::Straight);
            if out.done {
                assert_eq!(out.death_reason, Some(DeathReason::WallCollision));
                assert_eq!(out.reward, -10.0);
                died = true;
                break;
            }
        }
        assert!(died);
    }

    #[test]
    fn obstacles_scenario_has_valid_pillars_and_safe_spawn() {
        let env = SnakeEnv::from_scenario(ScenarioKind::Obstacles, RewardConfig::default());
        assert!(!env.obstacles.is_empty());
        for &seg in &env.snake {
            assert!(!env.is_obstacle(seg));
        }
        assert!(!env.is_obstacle(env.food));
    }

    #[test]
    fn classic_state_fits_in_11_bits() {
        let mut env = SnakeEnv::new(24, 18, RewardConfig::default());
        let obs = env.observe();
        assert!(obs.classic_bits < 2048);
        assert!(obs.smart_bits < 16384);
    }
}
