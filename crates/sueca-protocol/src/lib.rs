//! Ultra-fast persistent line protocol (SUECA-P1) and Agent abstraction.
//!
//! Supports both zero-overhead in-process Rust agents and completely isolated
//! external subprocess agents (C#, Java, Python, Rust, C++, etc.).

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

use sueca_core::{Card, CardSet};

pub const PROTOCOL_VERSION: u32 = 1;

/// Language- and architecture-agnostic per-move search budget limits enforced uniformly across agents.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchBudget {
    /// Per-move wall-clock budget in milliseconds (`0` = agent default / unbounded).
    pub time_ms: u64,
    /// Maximum MCTS simulations / rollouts / PIMC evaluations per move (`0` = agent default).
    pub iters: u64,
    /// Maximum hidden-hand determinizations / sampled worlds per move (`0` = agent default).
    pub worlds: u64,
    /// Maximum exact minimax / DDS lookahead depth in tricks (`None` = agent default, `Some(0)` = no exact DDS/minimax).
    pub depth: Option<u32>,
}

impl SearchBudget {
    pub fn format_go_command(&self) -> String {
        let mut s = format!("GO {}", self.time_ms);
        if self.iters > 0 {
            s.push_str(&format!(" iters={}", self.iters));
        }
        if self.worlds > 0 {
            s.push_str(&format!(" worlds={}", self.worlds));
        }
        if let Some(d) = self.depth {
            s.push_str(&format!(" depth={}", d));
        }
        s
    }
}

/// Uniform interface for any Sueca player (native Rust or isolated external process).
pub trait Agent {
    fn name(&self) -> &str;

    fn new_game(
        &mut self,
        game_id: u64,
        seat: u8,
        trump_card: Card,
        trump_owner: u8,
        leader: u8,
        hand: CardSet,
    ) -> Result<(), String>;

    fn on_play(&mut self, seat: u8, card: Card) -> Result<(), String>;

    fn choose_move(&mut self, budget: SearchBudget) -> Result<Card, String>;

    fn on_game_end(
        &mut self,
        _team0_pts: u8,
        _team1_pts: u8,
        _team0_mp: u8,
        _team1_mp: u8,
    ) -> Result<(), String> {
        Ok(())
    }

    fn shutdown(&mut self) {}
}

#[derive(Clone, Debug)]
pub struct ExternalAgentConfig {
    pub id: String,
    pub command: String,
    pub args: Vec<String>,
    pub workdir: Option<PathBuf>,
    pub startup_timeout_ms: u64,
    pub move_timeout_ms: u64,
}

/// Persistent subprocess agent communicating over stdin/stdout with SUECA-P1.
pub struct ExternalAgent {
    label: String,
    child: Child,
    stdin: BufWriter<ChildStdin>,
    rx: Receiver<Result<String, String>>,
    move_timeout: Duration,
    closed: bool,
}

impl ExternalAgent {
    pub fn spawn(cfg: &ExternalAgentConfig) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(dir) = &cfg.workdir {
            cmd.current_dir(dir);
        }

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Failed to spawn agent '{}' ({} {:?}): {}",
                cfg.id, cfg.command, cfg.args, e
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("Agent '{}' has no stdin", cfg.id))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("Agent '{}' has no stdout", cfg.id))?;

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::with_capacity(64);
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(Err("EOF from agent stdout".to_string()));
                        break;
                    }
                    Ok(_) => {
                        let trimmed = line.trim().to_string();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if tx.send(Ok(trimmed)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("Read error from agent stdout: {}", e)));
                        break;
                    }
                }
            }
        });

        let mut agent = Self {
            label: cfg.id.clone(),
            child,
            stdin: BufWriter::with_capacity(4096, stdin),
            rx,
            move_timeout: Duration::from_millis(cfg.move_timeout_ms.max(100)),
            closed: false,
        };

        agent.send_line(&format!("HELLO {}", PROTOCOL_VERSION))?;
        let startup_timeout = Duration::from_millis(cfg.startup_timeout_ms.max(500));
        let reply = agent.recv_line(startup_timeout)?;
        if let Some(rest) = reply.strip_prefix("READY") {
            let reported = rest.trim();
            if !reported.is_empty() {
                agent.label = format!("{}({})", cfg.id, reported);
            }
            Ok(agent)
        } else {
            Err(format!(
                "Agent '{}' invalid handshake reply: '{}' (expected 'READY <name>')",
                cfg.id, reply
            ))
        }
    }

    #[inline]
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("Failed writing to agent '{}': {}", self.label, e))
    }

    #[inline]
    fn write_buffered(&mut self, line: &str) -> Result<(), String> {
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .map_err(|e| format!("Failed buffering write to agent '{}': {}", self.label, e))
    }

    fn recv_line(&self, timeout: Duration) -> Result<String, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(Ok(line)) => Ok(line),
            Ok(Err(e)) => Err(format!("Agent '{}' error: {}", self.label, e)),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
                "Agent '{}' timed out after {:?}",
                self.label, timeout
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(format!("Agent '{}' disconnected unexpectedly", self.label))
            }
        }
    }
}

impl Agent for ExternalAgent {
    fn name(&self) -> &str {
        &self.label
    }

    fn new_game(
        &mut self,
        game_id: u64,
        seat: u8,
        trump_card: Card,
        trump_owner: u8,
        leader: u8,
        hand: CardSet,
    ) -> Result<(), String> {
        let mut msg = String::with_capacity(64);
        use std::fmt::Write as _;
        let _ = write!(
            msg,
            "NEW {} {} {} {} {}",
            game_id, seat, trump_card, trump_owner, leader
        );
        for c in hand.iter() {
            let _ = write!(msg, " {}", c);
        }
        self.write_buffered(&msg)
    }

    fn on_play(&mut self, seat: u8, card: Card) -> Result<(), String> {
        self.write_buffered(&format!("PLAY {} {}", seat, card))
    }

    fn choose_move(&mut self, budget: SearchBudget) -> Result<Card, String> {
        self.send_line(&budget.format_go_command())?;
        let effective_timeout = if budget.time_ms > 0 {
            self.move_timeout
                .max(Duration::from_millis(budget.time_ms + 2000))
        } else {
            self.move_timeout
        };
        let reply = self.recv_line(effective_timeout)?;
        let token = reply
            .strip_prefix("MOVE ")
            .ok_or_else(|| {
                format!(
                    "Agent '{}' bad reply '{}' (expected 'MOVE <card>')",
                    self.label, reply
                )
            })?
            .trim();
        Card::parse(token).ok_or_else(|| {
            format!(
                "Agent '{}' returned invalid card token '{}'",
                self.label, token
            )
        })
    }

    fn on_game_end(
        &mut self,
        team0_pts: u8,
        team1_pts: u8,
        team0_mp: u8,
        team1_mp: u8,
    ) -> Result<(), String> {
        self.send_line(&format!(
            "END {} {} {} {}",
            team0_pts, team1_pts, team0_mp, team1_mp
        ))
    }

    fn shutdown(&mut self) {
        if !self.closed {
            self.closed = true;
            let _ = self.send_line("QUIT");
            let _ = self.child.wait();
        }
    }
}

impl Drop for ExternalAgent {
    fn drop(&mut self) {
        if !self.closed {
            self.closed = true;
            let _ = self.send_line("QUIT");
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
