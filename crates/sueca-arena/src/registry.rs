//! Agent registry loader (`agents/registry.toml`) and uniform agent factory.
//!
//! Zero external dependencies: parses a clean subset of TOML sufficient for
//! `[agents."id"]` entries with string, integer, and string-array fields.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use sueca_protocol::{Agent, ExternalAgent, ExternalAgentConfig};

use crate::builtins::{HeuristicAgent, HumanAgent, RandomAgent};

#[derive(Clone, Debug)]
pub struct RegistryEntry {
    pub id: String,
    pub command: String,
    pub args: Vec<String>,
    pub workdir: Option<String>,
    pub description: String,
    pub status: String,
    pub startup_timeout_ms: u64,
    pub move_timeout_ms: u64,
}

#[derive(Clone, Debug, Default)]
pub struct AgentRegistry {
    pub root_dir: PathBuf,
    pub entries: BTreeMap<String, RegistryEntry>,
}

impl AgentRegistry {
    pub fn load(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading registry '{}': {}", path.display(), e))?;

        let root_dir = path
            .parent()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let mut entries: BTreeMap<String, RegistryEntry> = BTreeMap::new();
        let mut current: Option<RegistryEntry> = None;

        for (line_idx, raw_line) in content.lines().enumerate() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                if let Some(entry) = current.take() {
                    entries.insert(entry.id.clone(), entry);
                }
                let header = line[1..line.len() - 1].trim();
                let id = parse_agent_section(header).ok_or_else(|| {
                    format!(
                        "Registry line {}: unsupported section '[{}]'",
                        line_idx + 1,
                        header
                    )
                })?;
                current = Some(RegistryEntry {
                    id,
                    command: String::new(),
                    args: Vec::new(),
                    workdir: None,
                    description: String::new(),
                    status: "ready".to_string(),
                    startup_timeout_ms: 10_000,
                    move_timeout_ms: 15_000,
                });
                continue;
            }

            let entry = current.as_mut().ok_or_else(|| {
                format!(
                    "Registry line {}: key-value outside [agents.\"...\"] section",
                    line_idx + 1
                )
            })?;

            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| format!("Registry line {}: expected key = value", line_idx + 1))?;
            let key = k.trim();
            let val = v.trim();

            match key {
                "command" => entry.command = parse_toml_string(val, line_idx + 1)?,
                "workdir" => entry.workdir = Some(parse_toml_string(val, line_idx + 1)?),
                "description" => entry.description = parse_toml_string(val, line_idx + 1)?,
                "status" => entry.status = parse_toml_string(val, line_idx + 1)?,
                "args" => entry.args = parse_toml_string_array(val, line_idx + 1)?,
                "startup_timeout_ms" => {
                    entry.startup_timeout_ms = val.parse::<u64>().map_err(|_| {
                        format!("Registry line {}: invalid u64 '{}'", line_idx + 1, val)
                    })?;
                }
                "move_timeout_ms" => {
                    entry.move_timeout_ms = val.parse::<u64>().map_err(|_| {
                        format!("Registry line {}: invalid u64 '{}'", line_idx + 1, val)
                    })?;
                }
                _ => {}
            }
        }

        if let Some(entry) = current.take() {
            entries.insert(entry.id.clone(), entry);
        }

        Ok(Self { root_dir, entries })
    }

    #[allow(dead_code)]
    pub fn spawn_agent(&self, spec: &str, seed: u64) -> Result<Box<dyn Agent>, String> {
        self.spawn_agent_with_context(
            spec,
            seed,
            &[
                "P0".to_string(),
                "P1".to_string(),
                "P2".to_string(),
                "P3".to_string(),
            ],
            false,
        )
    }

    pub fn spawn_agent_with_context(
        &self,
        spec: &str,
        seed: u64,
        seat_names: &[String; 4],
        hotseat: bool,
    ) -> Result<Box<dyn Agent>, String> {
        match spec {
            "random" => return Ok(Box::new(RandomAgent::new(seed))),
            "heuristic" => return Ok(Box::new(HeuristicAgent::new())),
            "human" => {
                return Ok(Box::new(HumanAgent::with_context(
                    seat_names.clone(),
                    hotseat,
                )))
            }
            _ => {}
        }

        // Ad-hoc external command support: `cmd:python3 path/to/bot.py arg1`
        if let Some(cmd_str) = spec.strip_prefix("cmd:") {
            let parts = split_shell_words(cmd_str);
            if parts.is_empty() {
                return Err("Empty command in 'cmd:...' agent spec".to_string());
            }
            let cfg = ExternalAgentConfig {
                id: spec.to_string(),
                command: parts[0].clone(),
                args: parts[1..].to_vec(),
                workdir: Some(self.root_dir.clone()),
                startup_timeout_ms: 10_000,
                move_timeout_ms: 15_000,
            };
            return Ok(Box::new(ExternalAgent::spawn(&cfg)?));
        }

        let entry = self.entries.get(spec).ok_or_else(|| {
            format!(
                "Unknown agent '{}'. Run 'sueca-arena list' to see available agents.",
                spec
            )
        })?;

        if entry.command.is_empty() {
            return Err(format!(
                "Agent '{}' has no configured command (status: {})",
                entry.id, entry.status
            ));
        }

        let workdir = entry
            .workdir
            .as_ref()
            .map(|w| resolve_path(&self.root_dir, w))
            .unwrap_or_else(|| self.root_dir.clone());

        let command = if entry.command.contains('/') || entry.command.contains('\\') {
            resolve_path(&self.root_dir, &entry.command)
                .to_string_lossy()
                .to_string()
        } else {
            entry.command.clone()
        };

        let cfg = ExternalAgentConfig {
            id: entry.id.clone(),
            command,
            args: entry.args.clone(),
            workdir: Some(workdir),
            startup_timeout_ms: entry.startup_timeout_ms,
            move_timeout_ms: entry.move_timeout_ms,
        };

        Ok(Box::new(ExternalAgent::spawn(&cfg)?))
    }
}

fn resolve_path(root: &Path, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() {
        pb
    } else {
        root.join(pb)
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escape = false;
    for (i, ch) in line.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escape = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_agent_section(header: &str) -> Option<String> {
    let rest = header.strip_prefix("agents.")?;
    let trimmed = rest.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        Some(trimmed[1..trimmed.len() - 1].to_string())
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_toml_string(val: &str, line_num: usize) -> Result<String, String> {
    let s = val.trim();
    if !s.starts_with('"') || !s.ends_with('"') || s.len() < 2 {
        return Err(format!(
            "Registry line {}: expected quoted string",
            line_num
        ));
    }
    let inner = &s[1..s.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn parse_toml_string_array(val: &str, line_num: usize) -> Result<Vec<String>, String> {
    let s = val.trim();
    if !s.starts_with('[') || !s.ends_with(']') {
        return Err(format!(
            "Registry line {}: expected string array [...]",
            line_num
        ));
    }
    let inner = s[1..s.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut result = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut escape = false;

    for ch in inner.chars() {
        if escape {
            cur.push(ch);
            escape = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => {
                cur.push(ch);
                escape = true;
            }
            '"' => {
                cur.push(ch);
                in_quotes = !in_quotes;
            }
            ',' if !in_quotes => {
                let item = cur.trim();
                if !item.is_empty() {
                    result.push(parse_toml_string(item, line_num)?);
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let last = cur.trim();
    if !last.is_empty() {
        result.push(parse_toml_string(last, line_num)?);
    }
    Ok(result)
}

fn split_shell_words(input: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in input.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            c if c.is_whitespace() && !in_quotes => {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}
