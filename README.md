# Snake RL Studio (`snake_game_rl_rust`)

Full native Rust rewrite of [`snake_game_rl`](https://github.com/arifian853/snake_game_rl) — evolved into an interactive **Visual Reinforcement Learning Studio** with a GPU-accelerated **Liquid Glass** interface (`eframe` + `egui` + `wgpu`).

Runs natively on **macOS, Windows, and Linux** with zero Python/PyTorch/Electron dependencies.

---

## ✨ Highlights

### 🎮 Step-by-Step Experience & 4 Scenarios
- **Main Menu**: Clean entry point to **Play Manual**, **Train Agent**, or open the **Model Library** (`Save` / `Load` / `Watch Bot`).
- **4 Arena Scenarios**: `Classic` (`24×18`), `Compact` (`14×14`), `Wide` (`32×24`), and `Obstacles` (`24×18` with stone pillars).
- **Warm Beige & Calm Dark Modes**: Apple Liquid Glass interface powered by a GPU WGSL SDF shader (real rim refraction, frosted blur, specular highlights) with native system typography and a collapsible 3-tab Progressive Disclosure Inspector (`Otak`, `Progres`, `Setelan`).
- **Named Model Library**: Save checkpoints with custom names (`models/*.json`) along with scenario & score metadata, then load to watch the bot or resume training anytime.

### 🧠 3 Selectable Reinforcement Learning Algorithms (100% Pure Rust)
Switch between algorithms directly inside the app to compare how RL approaches behave:

1. **Q-Learning Classic (`11-bit` State — Baseline)**
   - Faithful rewrite of the original Python `snake_rl.py` + `q_learning_agent.py` (3 danger bits, 4 direction bits, 4 food direction bits → `2,048` compact `u16` states).
   - Fixed terminal-state Bellman update (`max_next_q = 0` when `done`).
2. **Double Q-Learning + Flood-Fill Safety (`14-bit` Smart State)**
   - Two independent tables (`Q_A` & `Q_B`) to eliminate maximization bias.
   - Adds 3 zero-allocation BFS **Flood-Fill trap sensors** so the snake avoids sealing itself inside dead-end coils.
3. **Double DQN (`16 → 24 → 16 → 3` Pure-Rust Neural Network)**
   - Implements the original repo's *Future Improvements* roadmap in 100% pure Rust:
     - Multi-Layer Perceptron (`LeakyReLU` + `Adam` optimizer + `Huber` TD Loss)
     - Experience Replay Buffer (`16,384` transitions)
     - Periodic Target Network synchronization

### 🔬 Visual RL Learning Lab
- **Sensor Radar Overlay**: Live 3-direction collision & flood-fill space percentage indicators right on the board + dashed food relative vector.
- **Live Agent Brain HUD**: Real-time Q-value bars (`Straight`, `Right`, `Left`) + **EXPLORE vs EXPLOIT** badge.
- **Live Neural Network Visualizer (DQN)**: Watch input neurons, hidden activations (`24` & `16`), positive/negative synaptic weights, and Q-value outputs update live as the snake trains!
- **State Bit-Matrix & Bellman Inspector (Tabular)**: Live 11-bit / 14-bit glowing state pills + exact substituted Bellman equation numbers on every step.
- **Real-Time Telemetry**: Learning curve (Score, Rolling Avg 100 ep, Epsilon `ε` decay), TD Loss curve, and Death Cause Breakdown (Wall / Self-Collision / Loop / Victory).
- **Save / Load Checkpoints**: Persist trained models to `models/*.json`.

---

## 🛠️ Build & Run Locally

Requires Rust (`rustup`):

```bash
git clone https://github.com/arifian853/snake_game_rl_rust.git
cd snake_game_rl_rust
cargo run --release
```

Run unit tests:

```bash
cargo test
```

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Arrow Keys` / `WASD` | Steer snake in **Manual Play** mode |
| `Space` | Play / Pause (or restart after Game Over in Manual mode) |
| `N` | Advance exactly **1 step** (ideal for inspecting Bellman / Neural Net updates) |
| `R` | Reset current episode |

---

## 📦 Cross-Platform Auto-Releases (macOS DMG, Windows EXE, Linux)

GitHub Actions automatically builds and publishes free cross-platform binaries whenever a version tag (`v*`) is pushed:
- **macOS (Apple Silicon & Intel)** — `SnakeRL-macOS-AppleSilicon.dmg` & `SnakeRL-macOS-Intel.dmg` (`Snake RL.app` + `/Applications` shortcut)
- **Windows (`x86_64`)** — `SnakeRL-Windows-x64.exe` & `SnakeRL-Windows-x64.zip`
- **Linux (`x86_64`)** — `SnakeRL-Linux-x64.tar.gz`

---

## 📁 Architecture

```text
snake_game_rl_rust/
├── Cargo.toml
├── src/
│   ├── main.rs            # Native eframe/wgpu application entrypoint
│   ├── env/mod.rs         # SnakeEnv, 11-bit/14-bit/16-dim encoders, zero-alloc BFS flood-fill
│   ├── agent/
│   │   ├── mod.rs         # AnyAgent enum, HyperParams, telemetry snapshots
│   │   ├── q_learning.rs  # Classic 11-bit Tabular Q-Learning
│   │   ├── double_q.rs    # Double Q-Learning + Flood-Fill state
│   │   └── dqn.rs         # Pure-Rust Double DQN (MLP + Adam + Experience Replay + Target Net)
│   ├── trainer/mod.rs     # Live visual trainer, speed controller, manual input queue, metrics
│   ├── storage/mod.rs     # JSON checkpoint save/load
│   └── ui/
│       ├── mod.rs         # Main Liquid Glass Studio layout & controls
│       ├── shader.rs      # Native WGSL animated Liquid Glass ambient backdrop shader
│       ├── theme.rs       # Liquid Glass palette, frosted cards, specular highlights, pills
│       ├── board.rs       # Smooth gradient Snake canvas + sensor radar + AI hint
│       ├── neural_viz.rs  # Live Neural Network visualizer + Bellman Equation inspector
│       └── charts.rs      # Learning curve, TD loss sparkline, death-cause bar
└── .github/workflows/     # CI & cross-platform release workflows
```

## 📝 License

MIT License.
