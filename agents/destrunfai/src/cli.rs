use std::env;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sueca_core::{Card, CardSet};

use crate::belief::BeliefState;
use crate::nn::SuecaNet;
use crate::search::{DestrunfaiEngine, MoveLimits, SearchParams};

fn find_default_weights(human: bool) -> Option<PathBuf> {
    let filename = if human {
        "destrunfai_human.szw"
    } else {
        "destrunfai_default.szw"
    };
    let mut candidates = vec![
        PathBuf::from("agents/destrunfai/weights").join(filename),
        PathBuf::from("weights").join(filename),
    ];
    if let Ok(exe) = env::current_exe() {
        if let Some(root) = exe
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            candidates.push(root.join("agents/destrunfai/weights").join(filename));
        }
    }
    candidates.into_iter().find(|p| p.exists())
}

pub fn run(human: bool) {
    let args: Vec<String> = env::args().skip(1).collect();

    if args.first().map(String::as_str) == Some("replay-datagen") {
        if args.len() != 3 {
            eprintln!("Usage: destrunfai-human replay-datagen <out.bin> <weights.szw>");
            std::process::exit(2);
        }
        let net = SuecaNet::load(Path::new(&args[2])).map(Arc::new);
        if let Err(error) = net.and_then(|net| {
            crate::datagen::replay_datagen(io::stdin().lock(), Path::new(&args[1]), net)
        }) {
            eprintln!("ERROR: {error}");
            std::process::exit(1);
        }
        return;
    }

    // Offline multi-threaded Expert Iteration Self-Play generator subcommand:
    // `destrunfai datagen <out.bin> <num_games> <threads> <seed> [weights.szw]`
    if args.first().map(|s| s.as_str()) == Some("datagen") {
        if args.len() < 5 {
            eprintln!(
                "Usage: destrunfai datagen <out.bin> <num_games> <threads> <seed> [weights.szw]"
            );
            std::process::exit(2);
        }
        let out_path = PathBuf::from(&args[1]);
        let num_games: usize = args[2].parse().expect("Invalid num_games");
        let threads: usize = args[3].parse().expect("Invalid threads");
        let seed: u64 = args[4].parse().expect("Invalid seed");
        let net = if let Some(w_path) = args.get(5) {
            Some(Arc::new(
                SuecaNet::load(Path::new(w_path)).expect("Failed loading teacher weights"),
            ))
        } else {
            None
        };
        if let Err(e) = crate::datagen::run_datagen(&out_path, num_games, threads, seed, net, human)
        {
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
        return;
    }

    // SUECA-P1 Persistent Agent Mode:
    // `destrunfai [--weights path.szw]`
    let mut params = SearchParams::default();
    params.human_aware = human;
    let label = if human {
        "destrunfai:human"
    } else {
        "destrunfai"
    };
    let mut explicit_weights: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" if i + 1 < args.len() => {
                explicit_weights = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let net: Option<Arc<SuecaNet>> =
        if let Some(wp) = explicit_weights.or_else(|| find_default_weights(human)) {
            match SuecaNet::load(&wp) {
                Ok(n) => Some(Arc::new(n)),
                Err(e) => {
                    eprintln!("[{label}] Warning: {}", e);
                    None
                }
            }
        } else {
            None
        };

    if human && net.is_none() {
        eprintln!("[{label}] Human weights are required");
        std::process::exit(1);
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut engine = DestrunfaiEngine::new(params, net, 0x535A_2026_0001);
    let mut belief: Option<BeliefState> = None;

    for raw in stdin.lock().lines() {
        let line = match raw {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        match parts[0] {
            "HELLO" => {
                let _ = writeln!(out, "READY {}", label);
                let _ = out.flush();
            }
            "NEW" => {
                let game_id: u64 = parts[1].parse().unwrap_or(0);
                let seat: u8 = parts[2].parse().unwrap();
                let trump_card = Card::parse(parts[3]).unwrap();
                let trump_owner: u8 = parts[4].parse().unwrap();
                let leader: u8 = parts[5].parse().unwrap();
                let mut hand = CardSet::EMPTY;
                for tok in &parts[6..] {
                    if let Some(c) = Card::parse(tok) {
                        hand.insert(c);
                    }
                }
                engine.reseed(
                    0x535A_2026_0001u64
                        .wrapping_add(game_id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add((seat as u64) * 1315423911),
                );
                belief = Some(BeliefState::new(
                    seat,
                    trump_card,
                    trump_owner,
                    leader,
                    hand,
                ));
            }
            "PLAY" => {
                if let Some(ref mut b) = belief {
                    let seat: u8 = parts[1].parse().unwrap();
                    let card = Card::parse(parts[2]).unwrap();
                    b.observe_play(seat, card);
                }
            }
            "GO" => {
                let mut limits = MoveLimits {
                    time_ms: parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0),
                    ..Default::default()
                };
                for tok in parts.iter().skip(2) {
                    if let Some(v) = tok.strip_prefix("iters=") {
                        limits.iters = v.parse().unwrap_or(0);
                    } else if let Some(v) = tok.strip_prefix("worlds=") {
                        limits.worlds = v.parse().unwrap_or(0);
                    } else if let Some(v) = tok.strip_prefix("depth=") {
                        limits.depth = v.parse().ok();
                    }
                }
                let b = belief.as_ref().expect("GO received before NEW");
                let chosen = engine.search_with_limits(b, limits);
                let _ = writeln!(out, "MOVE {}", chosen);
                let _ = out.flush();
            }
            "END" => {
                belief = None;
            }
            "QUIT" => {
                break;
            }
            _ => {}
        }
    }
}
