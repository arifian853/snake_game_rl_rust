use crate::agent::{AgentKind, AnyAgent};
use crate::env::ScenarioKind;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Resolves a writable directory for saved RL models:
/// - Uses `./models` when running inside a project workspace that already has a `models/` folder.
/// - Otherwise uses standard OS user app-data directories (crucial for installed macOS .app / DMG and Windows .exe!).
pub fn models_dir() -> PathBuf {
    let local = PathBuf::from("models");
    if local.is_dir() {
        return local;
    }

    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("SnakeRL")
            .join("models");
    }

    #[cfg(target_os = "windows")]
    if let Some(appdata) = std::env::var_os("APPDATA") {
        return PathBuf::from(appdata).join("SnakeRL").join("models");
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            return PathBuf::from(xdg).join("snake-rl").join("models");
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("snake-rl")
                .join("models");
        }
    }

    local
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedCheckpoint {
    pub version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_scenario")]
    pub scenario: ScenarioKind,
    pub episodes_trained: u64,
    pub best_score: u32,
    pub agent: AnyAgent,
}

fn default_scenario() -> ScenarioKind {
    ScenarioKind::Classic
}

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub path: PathBuf,
    pub name: String,
    pub agent_kind: AgentKind,
    pub scenario: ScenarioKind,
    pub episodes_trained: u64,
    pub best_score: u32,
}

pub fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "snake-model".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn save_checkpoint<P: AsRef<Path>>(
    path: P,
    name: &str,
    scenario: ScenarioKind,
    episodes_trained: u64,
    best_score: u32,
    agent: &AnyAgent,
) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Gagal membuat folder model: {e}"))?;
        }
    }
    let ckpt = SavedCheckpoint {
        version: 2,
        name: name.trim().to_string(),
        scenario,
        episodes_trained,
        best_score,
        agent: agent.clone(),
    };
    let json =
        serde_json::to_string_pretty(&ckpt).map_err(|e| format!("Gagal menyimpan model: {e}"))?;
    fs::write(path, json).map_err(|e| format!("Gagal menulis file model: {e}"))?;
    Ok(())
}

pub fn save_named_model(
    name: &str,
    scenario: ScenarioKind,
    episodes_trained: u64,
    best_score: u32,
    agent: &AnyAgent,
) -> Result<PathBuf, String> {
    let slug = sanitize_filename(name);
    let path = models_dir().join(format!("{slug}.json"));
    let display = if name.trim().is_empty() {
        slug.as_str()
    } else {
        name.trim()
    };
    save_checkpoint(&path, display, scenario, episodes_trained, best_score, agent)?;
    Ok(path)
}

pub fn load_checkpoint<P: AsRef<Path>>(path: P) -> Result<SavedCheckpoint, String> {
    let raw = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("File model tidak ditemukan: {e}"))?;
    let mut ckpt: SavedCheckpoint =
        serde_json::from_str(&raw).map_err(|e| format!("Format model tidak valid: {e}"))?;
    if ckpt.name.is_empty() {
        ckpt.name = path
            .as_ref()
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Model")
            .to_string();
    }
    Ok(ckpt)
}

pub fn list_models() -> Vec<ModelEntry> {
    let Ok(rd) = fs::read_dir(models_dir()) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let path = item.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if let Ok(ckpt) = load_checkpoint(&path) {
            entries.push(ModelEntry {
                path,
                name: ckpt.name,
                agent_kind: ckpt.agent.kind(),
                scenario: ckpt.scenario,
                episodes_trained: ckpt.episodes_trained,
                best_score: ckpt.best_score,
            });
        }
    }
    entries.sort_by(|a, b| {
        b.best_score
            .cmp(&a.best_score)
            .then_with(|| b.episodes_trained.cmp(&a.episodes_trained))
    });
    entries
}

pub fn delete_model<P: AsRef<Path>>(path: P) -> Result<(), String> {
    fs::remove_file(path).map_err(|e| format!("Gagal menghapus model: {e}"))
}

pub fn rename_model<P: AsRef<Path>>(old_path: P, new_name: &str) -> Result<PathBuf, String> {
    let old_path = old_path.as_ref();
    let trimmed = new_name.trim();
    if trimmed.is_empty() {
        return Err("Nama model tidak boleh kosong.".to_string());
    }

    let mut ckpt = load_checkpoint(old_path)?;
    ckpt.name = trimmed.to_string();

    let new_slug = sanitize_filename(trimmed);
    let new_path = models_dir().join(format!("{new_slug}.json"));

    if new_path != old_path && new_path.exists() {
        return Err(format!("Model dengan nama \"{trimmed}\" sudah ada."));
    }

    save_checkpoint(
        &new_path,
        &ckpt.name,
        ckpt.scenario,
        ckpt.episodes_trained,
        ckpt.best_score,
        &ckpt.agent,
    )?;

    if new_path != old_path {
        let _ = fs::remove_file(old_path);
    }

    Ok(new_path)
}

pub fn next_unique_model_name(prefix: &str) -> String {
    let existing = list_models();
    for n in 1..=999 {
        let candidate = format!("{prefix}-{n}");
        let slug = sanitize_filename(&candidate);
        let taken = existing.iter().any(|m| {
            m.path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|stem| stem == slug)
                .unwrap_or(false)
        });
        if !taken {
            return candidate;
        }
    }
    format!("{prefix}-baru")
}
