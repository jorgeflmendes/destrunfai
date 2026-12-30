use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use sueca_core::{Deal, FastRng, GameOutcome, GameState};
use sueca_protocol::{Agent, SearchBudget};

use sueca_arena::registry::AgentRegistry;

#[derive(Default, Clone, Debug)]
struct MatchStats {
    games: u64,
    wins: [u64; 2],
    draws: u64,
    card_points: [u64; 2],
    match_points: [u64; 2],
    capotes: [u64; 2],
    bandeiras: [u64; 2],
    /// Paired duplicate score differences: (Team0_pair - Team1_pair) in card points
    pair_card_diffs: Vec<i32>,
    pair_mp_diffs: Vec<i32>,
    pair_match_points: Vec<[i32; 2]>,
}

impl MatchStats {
    fn record_game(&mut self, out: GameOutcome) {
        self.games += 1;
        self.card_points[0] += out.card_points[0] as u64;
        self.card_points[1] += out.card_points[1] as u64;
        self.match_points[0] += out.match_points[0] as u64;
        self.match_points[1] += out.match_points[1] as u64;

        if out.card_points[0] > out.card_points[1] {
            self.wins[0] += 1;
        } else if out.card_points[1] > out.card_points[0] {
            self.wins[1] += 1;
        } else {
            self.draws += 1;
        }

        for t in 0..2 {
            if out.card_points[t] == 120 {
                self.bandeiras[t] += 1;
            } else if out.card_points[t] >= 91 {
                self.capotes[t] += 1;
            }
        }
    }

    fn record_duplicate_pair(&mut self, first: GameOutcome, second: GameOutcome) {
        // In both hands of the duplicate pair, Team 0 is always seats {0, 2} and Team 1 is seats {1, 3};
        // the deal itself was rotated by 1 seat so Team 0 and Team 1 swapped the exact cards!
        let t0_pts = first.card_points[0] as i32 + second.card_points[0] as i32;
        let t1_pts = first.card_points[1] as i32 + second.card_points[1] as i32;
        self.pair_card_diffs.push(t0_pts - t1_pts);

        let t0_mp = first.match_points[0] as i32 + second.match_points[0] as i32;
        let t1_mp = first.match_points[1] as i32 + second.match_points[1] as i32;
        self.pair_mp_diffs.push(t0_mp - t1_mp);
        self.pair_match_points.push([t0_mp, t1_mp]);
    }

    fn merge(&mut self, other: MatchStats) {
        self.games += other.games;
        self.wins[0] += other.wins[0];
        self.wins[1] += other.wins[1];
        self.draws += other.draws;
        self.card_points[0] += other.card_points[0];
        self.card_points[1] += other.card_points[1];
        self.match_points[0] += other.match_points[0];
        self.match_points[1] += other.match_points[1];
        self.capotes[0] += other.capotes[0];
        self.capotes[1] += other.capotes[1];
        self.bandeiras[0] += other.bandeiras[0];
        self.bandeiras[1] += other.bandeiras[1];
        self.pair_card_diffs.extend(other.pair_card_diffs);
        self.pair_mp_diffs.extend(other.pair_mp_diffs);
        self.pair_match_points.extend(other.pair_match_points);
    }
}

fn play_single_game(
    game_id: u64,
    deal: &Deal,
    agents: &mut [Box<dyn Agent>; 4],
    budget: SearchBudget,
    verbose: bool,
) -> Result<GameOutcome, String> {
    let mut state = GameState::from_deal(deal);

    for seat in 0..4u8 {
        agents[seat as usize].new_game(
            game_id,
            seat,
            deal.trump_card,
            deal.trump_owner,
            deal.first_leader,
            deal.hands[seat as usize],
        )?;
    }

    if verbose {
        println!(
            "[Game {}] trump={} (owner={}) leader={}",
            game_id, deal.trump_card, deal.trump_owner, deal.first_leader
        );
    }

    while !state.is_finished() {
        let seat = state.to_move;
        let card = agents[seat as usize].choose_move(budget)?;
        let trick_res = state.play(card).map_err(|e| {
            format!(
                "Game {} | Seat {} ({}) illegal move: {}",
                game_id,
                seat,
                agents[seat as usize].name(),
                e
            )
        })?;

        for a in agents.iter_mut() {
            a.on_play(seat, card)?;
        }

        if verbose {
            if let Some(res) = trick_res {
                println!(
                    "  seat {} -> {} | trick won by seat {} (Team {}, +{} pts)",
                    seat, card, res.winner, res.winning_team, res.points
                );
            } else {
                println!("  seat {} -> {}", seat, card);
            }
        }
    }

    let out = state.outcome().unwrap();
    for a in agents.iter_mut() {
        a.on_game_end(
            out.card_points[0],
            out.card_points[1],
            out.match_points[0],
            out.match_points[1],
        )?;
    }

    Ok(out)
}

fn find_default_registry() -> PathBuf {
    let candidates = [
        PathBuf::from("agents/registry.toml"),
        PathBuf::from("../agents/registry.toml"),
        PathBuf::from("../../agents/registry.toml"),
    ];
    for c in candidates {
        if c.exists() {
            return c;
        }
    }
    PathBuf::from("agents/registry.toml")
}

fn print_usage() {
    println!(
        r#"sueca-arena: play Sueca and benchmark agents

USAGE:
  sueca-arena list [--registry PATH]
  sueca-arena smoke <agent_id> [--games N] [--seed S] [--time-ms T] [--registry PATH]
  sueca-arena play [OPTIONS]
  sueca-arena match [OPTIONS]

PLAY OPTIONS (Manual Human vs Bots / Hot-Seat):
  --seat <0..3>       Your seat (default: 0, Team 0)
  --partner <id>      Partner bot (default: heuristic)
  --opp <id>          Both opponent bots (default: mcts:ismcts-fast if ready, else heuristic)
  --opp1 <id>         First opponent bot (overrides --opp)
  --opp2 <id>         Second opponent bot (overrides --opp)
  --p0..--p3 <id>     Assign a seat by agent ID or use 'human' for local players
  --target-mp <N>     Play official Sueca match until a team reaches N match points (default: 4)
  --games <N>         Play exactly N hands instead of target match points
  --seed <S>          Fixed RNG seed (default: random from system clock)
  --time-ms <T>       Common wall-clock move budget in ms passed to bots
  --iters <N>         Common MCTS/rollout/evaluation iteration cap per move
  --worlds <W>        Common sampled hidden-hand worlds cap per move
  --depth <D>         Common exact minimax/DDS trick-depth cap (0 = disable exact DDS/minimax)
  --wizard            Interactive menu to choose seat and bots from registry
  --registry <PATH>   Path to agents/registry.toml

MATCH OPTIONS (Automated Benchmarks):
  --p0 <id>           Agent for seat 0 (Team 0)
  --p1 <id>           Agent for seat 1 (Team 1)
  --p2 <id>           Agent for seat 2 (Team 0)
  --p3 <id>           Agent for seat 3 (Team 1)
  --team0 <id>        Shorthand: sets both --p0 and --p2
  --team1 <id>        Shorthand: sets both --p1 and --p3
  --games <N>         Number of deals (default: 100). With --duplicate, plays 2*N games.
  --duplicate         Enable duplicate deals (each deal played twice with swapped teams)
  --seed <S>          Deterministic RNG seed (default: 42)
  --time-ms <T>       Common wall-clock move budget in ms (default: 0 = agent default)
  --iters <N>         Common MCTS/rollout/evaluation iteration cap per move (default: 0)
  --worlds <W>        Common sampled hidden-hand worlds cap per move (default: 0)
  --depth <D>         Common exact minimax/DDS trick-depth cap (0 = disable exact DDS/minimax)
  --threads <K>       Number of parallel worker threads (default: 1)
  --registry <PATH>   Path to agents/registry.toml
  --verbose           Print move-by-move trace

BUILT-IN AGENTS:
  random              Zero-overhead uniform random legal player
  heuristic           Rule-based Portuguese Sueca heuristic baseline
  human               Interactive CLI human player
  cmd:<command ...>   Run any ad-hoc SUECA-P1 external executable directly
"#
    );
}

struct MatchArgs {
    seats: [String; 4],
    games: u64,
    duplicate: bool,
    seed: u64,
    budget: SearchBudget,
    threads: usize,
    verbose: bool,
    json: bool,
    registry_path: PathBuf,
}

fn run_match(args: MatchArgs, registry: &AgentRegistry) -> Result<(), String> {
    let total_deals = args.games;
    let threads = if args.seats.iter().any(|s| s == "human") {
        1
    } else {
        args.threads.max(1).min(total_deals.max(1) as usize)
    };

    // Pre-generate all deals deterministically so single-thread and multi-thread runs are identical.
    let mut rng = FastRng::new(args.seed);
    let deals: Vec<Deal> = (0..total_deals)
        .map(|i| Deal::random(&mut rng, (i % 4) as u8))
        .collect();

    if !args.json {
        println!(
            "Match: Team 0 [P0={}, P2={}] vs Team 1 [P1={}, P3={}]",
            args.seats[0], args.seats[2], args.seats[1], args.seats[3]
        );
        let depth_str = args
            .budget
            .depth
            .map(|d| d.to_string())
            .unwrap_or_else(|| "auto".to_string());
        println!(
            "Config: deals={} ({} total games), duplicate={}, seed={}, time_ms={}, iters={}, worlds={}, depth={}, threads={}",
            total_deals,
            if args.duplicate { total_deals * 2 } else { total_deals },
            args.duplicate,
            args.seed,
            args.budget.time_ms,
            args.budget.iters,
            args.budget.worlds,
            depth_str,
            threads
        );
    }

    let start = Instant::now();
    let chunk_size = (deals.len() + threads - 1) / threads;

    let merged = thread::scope(|scope| -> Result<MatchStats, String> {
        let mut handles = Vec::with_capacity(threads);

        for (worker_idx, chunk) in deals.chunks(chunk_size).enumerate() {
            let seats = args.seats.clone();
            let reg = registry.clone();
            let duplicate = args.duplicate;
            let budget = args.budget;
            let verbose = args.verbose;
            let base_seed = args
                .seed
                .wrapping_add((worker_idx as u64 + 1) * 0x9E37_79B9);
            let base_deal_id = (worker_idx * chunk_size) as u64;

            handles.push(scope.spawn(move || -> Result<MatchStats, String> {
                let hotseat = seats.iter().filter(|s| s.as_str() == "human").count() > 1;
                let mut agents: [Box<dyn Agent>; 4] = [
                    reg.spawn_agent_with_context(
                        &seats[0],
                        base_seed.wrapping_add(1),
                        &seats,
                        hotseat,
                    )?,
                    reg.spawn_agent_with_context(
                        &seats[1],
                        base_seed.wrapping_add(2),
                        &seats,
                        hotseat,
                    )?,
                    reg.spawn_agent_with_context(
                        &seats[2],
                        base_seed.wrapping_add(3),
                        &seats,
                        hotseat,
                    )?,
                    reg.spawn_agent_with_context(
                        &seats[3],
                        base_seed.wrapping_add(4),
                        &seats,
                        hotseat,
                    )?,
                ];

                let mut stats = MatchStats::default();
                for (offset, deal) in chunk.iter().enumerate() {
                    let deal_id = base_deal_id + offset as u64;
                    let game_a_id = if duplicate { deal_id * 2 } else { deal_id };
                    let out_a =
                        match play_single_game(game_a_id, deal, &mut agents, budget, verbose) {
                            Ok(o) => o,
                            Err(e) if e == "USER_QUIT" => break,
                            Err(e) => return Err(e),
                        };
                    stats.record_game(out_a);

                    if duplicate {
                        let rotated = deal.rotated(1);
                        let out_b = match play_single_game(
                            game_a_id + 1,
                            &rotated,
                            &mut agents,
                            budget,
                            verbose,
                        ) {
                            Ok(o) => o,
                            Err(e) if e == "USER_QUIT" => break,
                            Err(e) => return Err(e),
                        };
                        stats.record_game(out_b);
                        stats.record_duplicate_pair(out_a, out_b);
                    }
                }

                for a in agents.iter_mut() {
                    a.shutdown();
                }

                Ok(stats)
            }));
        }

        let mut total = MatchStats::default();
        for h in handles {
            let worker_stats = h
                .join()
                .map_err(|_| "Worker thread panicked".to_string())??;
            total.merge(worker_stats);
        }
        Ok(total)
    })?;

    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let gps = if secs > 0.0 {
        merged.games as f64 / secs
    } else {
        0.0
    };

    if args.json {
        let diffs_str: Vec<String> = merged
            .pair_card_diffs
            .iter()
            .map(|d| d.to_string())
            .collect();
        let mp_diffs_str: Vec<String> =
            merged.pair_mp_diffs.iter().map(|d| d.to_string()).collect();
        println!(
            "{{\"seats\":[\"{}\",\"{}\",\"{}\",\"{}\"],\"games\":{},\"duplicate\":{},\"seed\":{},\"elapsed_secs\":{:.6},\"games_per_sec\":{:.3},\"wins\":[{},{}],\"draws\":{},\"card_points\":[{},{}],\"match_points\":[{},{}],\"capotes\":[{},{}],\"bandeiras\":[{},{}],\"pair_card_diffs\":[{}],\"pair_mp_diffs\":[{}],\"pair_match_points\":{:?},\"time_ms\":{}}}",
            args.seats[0],
            args.seats[1],
            args.seats[2],
            args.seats[3],
            merged.games,
            args.duplicate,
            args.seed,
            secs,
            gps,
            merged.wins[0],
            merged.wins[1],
            merged.draws,
            merged.card_points[0],
            merged.card_points[1],
            merged.match_points[0],
            merged.match_points[1],
            merged.capotes[0],
            merged.capotes[1],
            merged.bandeiras[0],
            merged.bandeiras[1],
            diffs_str.join(","),
            mp_diffs_str.join(","),
            merged.pair_match_points,
            args.budget.time_ms
        );
        return Ok(());
    }

    let g = merged.games.max(1) as f64;
    println!(
        "\n=== RESULTS ({} games in {:.3}s | {:.1} games/s) ===",
        merged.games, secs, gps
    );
    println!(
        "Team 0 (P0={}, P2={}): wins={} ({:.2}%), avg_pts={:.2}/120, match_pts={} (capotes={}, bandeiras={})",
        args.seats[0],
        args.seats[2],
        merged.wins[0],
        (merged.wins[0] as f64 / g) * 100.0,
        merged.card_points[0] as f64 / g,
        merged.match_points[0],
        merged.capotes[0],
        merged.bandeiras[0],
    );
    println!(
        "Team 1 (P1={}, P3={}): wins={} ({:.2}%), avg_pts={:.2}/120, match_pts={} (capotes={}, bandeiras={})",
        args.seats[1],
        args.seats[3],
        merged.wins[1],
        (merged.wins[1] as f64 / g) * 100.0,
        merged.card_points[1] as f64 / g,
        merged.match_points[1],
        merged.capotes[1],
        merged.bandeiras[1],
    );
    println!(
        "Draws (60-60): {} ({:.2}%)",
        merged.draws,
        (merged.draws as f64 / g) * 100.0
    );

    if args.duplicate && !merged.pair_card_diffs.is_empty() {
        let n = merged.pair_card_diffs.len() as f64;
        let mean_pts = merged
            .pair_card_diffs
            .iter()
            .map(|&d| d as f64)
            .sum::<f64>()
            / n;
        let var_pts = if n > 1.0 {
            merged
                .pair_card_diffs
                .iter()
                .map(|&d| {
                    let diff = d as f64 - mean_pts;
                    diff * diff
                })
                .sum::<f64>()
                / (n - 1.0)
        } else {
            0.0
        };
        let ci95 = 1.96 * (var_pts / n).sqrt();
        let mean_mp = merged.pair_mp_diffs.iter().map(|&d| d as f64).sum::<f64>() / n;
        let pair_wins0 = merged.pair_card_diffs.iter().filter(|&&d| d > 0).count();
        let pair_wins1 = merged.pair_card_diffs.iter().filter(|&&d| d < 0).count();
        let pair_ties = merged.pair_card_diffs.iter().filter(|&&d| d == 0).count();

        println!(
            "Duplicate Pairs (n={}): Team0 - Team1 card_pts/pair = {:+.2} ± {:.2} (95% CI) | match_pts/pair = {:+.3} | pair W/D/L = {}/{}/{}",
            merged.pair_card_diffs.len(),
            mean_pts,
            ci95,
            mean_mp,
            pair_wins0,
            pair_ties,
            pair_wins1
        );
    }

    Ok(())
}

fn clock_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}

fn prompt_line(prompt: &str) -> Result<String, String> {
    print!("{}", prompt);
    let _ = io::stdout().flush();
    let mut s = String::new();
    let n = io::stdin()
        .read_line(&mut s)
        .map_err(|e| format!("Failed reading input: {}", e))?;
    if n == 0 {
        return Err("USER_QUIT".to_string());
    }
    Ok(s.trim().to_string())
}

fn available_playable_agents(reg: &AgentRegistry) -> Vec<(String, String)> {
    let mut list = vec![
        ("human".to_string(), "Human player (CLI)".to_string()),
        (
            "heuristic".to_string(),
            "Native Sueca heuristic (Rust)".to_string(),
        ),
        (
            "random".to_string(),
            "Native random agent (Rust)".to_string(),
        ),
    ];
    for entry in reg.entries.values() {
        if entry.status == "ready" || entry.status == "slow" {
            list.push((entry.id.clone(), entry.description.clone()));
        }
    }
    list
}

fn pick_agent_interactive(
    role_prompt: &str,
    default_id: &str,
    options: &[(String, String)],
) -> Result<String, String> {
    loop {
        let ans = prompt_line(&format!(" {} [ENTER = {}]: ", role_prompt, default_id))?;
        if ans.is_empty() {
            return Ok(default_id.to_string());
        }
        if ans.eq_ignore_ascii_case("q") || ans.eq_ignore_ascii_case("quit") {
            return Err("USER_QUIT".to_string());
        }
        if let Ok(idx) = ans.parse::<usize>() {
            if idx >= 1 && idx <= options.len() {
                return Ok(options[idx - 1].0.clone());
            }
        }
        if options.iter().any(|(id, _)| id == &ans) || ans.starts_with("cmd:") {
            return Ok(ans);
        }
        println!(
            "  Invalid option. Choose a number (1-{}) or agent ID.",
            options.len()
        );
    }
}

struct PlayArgs {
    seats: [String; 4],
    target_mp: Option<u64>,
    games: Option<u64>,
    seed: u64,
    budget: SearchBudget,
}

fn run_play(args: PlayArgs, reg: &AgentRegistry) -> Result<(), String> {
    let hotseat = args.seats.iter().filter(|s| s.as_str() == "human").count() > 1;
    let mut rng = FastRng::new(args.seed);

    println!("\n================================================================");
    println!(" Sueca Arena (manual play)");
    println!(" Team 0: P0 ({}) + P2 ({})", args.seats[0], args.seats[2]);
    println!(" Team 1: P1 ({}) + P3 ({})", args.seats[1], args.seats[3]);
    match (args.games, args.target_mp) {
        (Some(n), _) => println!(" Format: {} hand(s) | Seed: {}", n, args.seed),
        (None, Some(t)) => println!(" Format: Match to {} match points | Seed: {}", t, args.seed),
        (None, None) => println!(" Format: Match to 4 match points | Seed: {}", args.seed),
    }
    if hotseat {
        println!(" Hot-seat mode enabled (multiple human players).");
    }
    println!("================================================================");

    let mut agents: [Box<dyn Agent>; 4] = [
        reg.spawn_agent_with_context(
            &args.seats[0],
            args.seed.wrapping_add(1),
            &args.seats,
            hotseat,
        )?,
        reg.spawn_agent_with_context(
            &args.seats[1],
            args.seed.wrapping_add(2),
            &args.seats,
            hotseat,
        )?,
        reg.spawn_agent_with_context(
            &args.seats[2],
            args.seed.wrapping_add(3),
            &args.seats,
            hotseat,
        )?,
        reg.spawn_agent_with_context(
            &args.seats[3],
            args.seed.wrapping_add(4),
            &args.seats,
            hotseat,
        )?,
    ];

    let mut total_mp = [0u64; 2];
    let mut total_card_pts = [0u64; 2];
    let mut hand_wins = [0u64; 2];
    let mut draws = 0u64;
    let mut hands_played = 0u64;
    let target_mp = args.target_mp.unwrap_or(4);

    loop {
        if let Some(max_games) = args.games {
            if hands_played >= max_games {
                break;
            }
        } else if total_mp[0] >= target_mp || total_mp[1] >= target_mp {
            break;
        }

        let deal = Deal::random(&mut rng, (hands_played % 4) as u8);
        match play_single_game(hands_played, &deal, &mut agents, args.budget, false) {
            Ok(out) => {
                hands_played += 1;
                total_card_pts[0] += out.card_points[0] as u64;
                total_card_pts[1] += out.card_points[1] as u64;
                total_mp[0] += out.match_points[0] as u64;
                total_mp[1] += out.match_points[1] as u64;
                if out.card_points[0] > out.card_points[1] {
                    hand_wins[0] += 1;
                } else if out.card_points[1] > out.card_points[0] {
                    hand_wins[1] += 1;
                } else {
                    draws += 1;
                }

                println!(
                    " MATCH SCORE (after {} hands): Team 0 [{} mp] - [{} mp] Team 1{}",
                    hands_played,
                    total_mp[0],
                    total_mp[1],
                    if args.games.is_none() {
                        format!(" (target: {} mp)", target_mp)
                    } else {
                        String::new()
                    }
                );
            }
            Err(e) if e == "USER_QUIT" => {
                println!("\nMatch ended by the player.");
                break;
            }
            Err(e) => {
                for a in agents.iter_mut() {
                    a.shutdown();
                }
                return Err(e);
            }
        }
    }

    for a in agents.iter_mut() {
        a.shutdown();
    }

    if hands_played > 0 {
        println!("\n================================================================");
        println!(" FINAL RESULTS ({} hands played)", hands_played);
        println!(
            " Team 0 (P0={}, P2={}): {} mp | {} wins | average {:.1} pts/hand",
            args.seats[0],
            args.seats[2],
            total_mp[0],
            hand_wins[0],
            total_card_pts[0] as f64 / hands_played as f64
        );
        println!(
            " Team 1 (P1={}, P3={}): {} mp | {} wins | average {:.1} pts/hand",
            args.seats[1],
            args.seats[3],
            total_mp[1],
            hand_wins[1],
            total_card_pts[1] as f64 / hands_played as f64
        );
        if draws > 0 {
            println!(" Draws (60-60): {}", draws);
        }
        if total_mp[0] > total_mp[1] {
            println!(" >>> MATCH WINNER: TEAM 0! <<<");
        } else if total_mp[1] > total_mp[0] {
            println!(" >>> MATCH WINNER: TEAM 1! <<<");
        } else {
            println!(" >>> MATCH DRAWN! <<<");
        }
        println!("================================================================");
    }

    Ok(())
}

fn load_registry_or_empty(path: &Path) -> AgentRegistry {
    if path.exists() {
        match AgentRegistry::load(path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Warning: {}", e);
                AgentRegistry::default()
            }
        }
    } else {
        AgentRegistry::default()
    }
}

fn main() {
    if let Err(e) = run() {
        if e != "USER_QUIT" {
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() || raw_args[0] == "-h" || raw_args[0] == "--help" {
        print_usage();
        return Ok(());
    }

    let sub = raw_args[0].as_str();
    let rest = &raw_args[1..];

    match sub {
        "list" => {
            let mut reg_path = find_default_registry();
            let mut i = 0;
            while i < rest.len() {
                if rest[i] == "--registry" && i + 1 < rest.len() {
                    reg_path = PathBuf::from(&rest[i + 1]);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let reg = load_registry_or_empty(&reg_path);
            println!("Built-in agents (native Rust, zero IPC overhead):");
            println!(
                "  {:<24} {:<10} {}",
                "random", "ready", "Uniform random legal player"
            );
            println!(
                "  {:<24} {:<10} {}",
                "heuristic", "ready", "Rule-based Portuguese Sueca baseline"
            );
            println!(
                "  {:<24} {:<10} {}",
                "human", "ready", "Interactive CLI human player"
            );
            println!("\nRegistered external agents ({}):", reg_path.display());
            if reg.entries.is_empty() {
                println!("  (none)");
            } else {
                for entry in reg.entries.values() {
                    println!(
                        "  {:<24} {:<10} {}",
                        entry.id, entry.status, entry.description
                    );
                }
            }
            Ok(())
        }
        "play" => {
            let mut reg_path = find_default_registry();
            let mut seat_opt: Option<usize> = None;
            let mut partner_opt: Option<String> = None;
            let mut opp1_opt: Option<String> = None;
            let mut opp2_opt: Option<String> = None;
            let mut explicit_seats: [Option<String>; 4] = [None, None, None, None];
            let mut target_mp: Option<u64> = Some(4);
            let mut games: Option<u64> = None;
            let mut seed: Option<u64> = None;
            let mut budget = SearchBudget::default();
            let mut wizard = false;

            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--seat" if i + 1 < rest.len() => {
                        let s: usize = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --seat (0..3)".to_string())?;
                        if s > 3 {
                            return Err("Invalid --seat: must be 0..3".to_string());
                        }
                        seat_opt = Some(s);
                        i += 2;
                    }
                    "--partner" if i + 1 < rest.len() => {
                        partner_opt = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--opp" if i + 1 < rest.len() => {
                        opp1_opt = Some(rest[i + 1].clone());
                        opp2_opt = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--opp1" if i + 1 < rest.len() => {
                        opp1_opt = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--opp2" if i + 1 < rest.len() => {
                        opp2_opt = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--p0" if i + 1 < rest.len() => {
                        explicit_seats[0] = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--p1" if i + 1 < rest.len() => {
                        explicit_seats[1] = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--p2" if i + 1 < rest.len() => {
                        explicit_seats[2] = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--p3" if i + 1 < rest.len() => {
                        explicit_seats[3] = Some(rest[i + 1].clone());
                        i += 2;
                    }
                    "--target-mp" if i + 1 < rest.len() => {
                        target_mp = Some(
                            rest[i + 1]
                                .parse()
                                .map_err(|_| "Invalid --target-mp".to_string())?,
                        );
                        i += 2;
                    }
                    "--games" if i + 1 < rest.len() => {
                        games = Some(
                            rest[i + 1]
                                .parse()
                                .map_err(|_| "Invalid --games".to_string())?,
                        );
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        seed = Some(
                            rest[i + 1]
                                .parse()
                                .map_err(|_| "Invalid --seed".to_string())?,
                        );
                        i += 2;
                    }
                    "--time-ms" if i + 1 < rest.len() => {
                        budget.time_ms = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --time-ms".to_string())?;
                        i += 2;
                    }
                    "--iters" if i + 1 < rest.len() => {
                        budget.iters = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --iters".to_string())?;
                        i += 2;
                    }
                    "--worlds" if i + 1 < rest.len() => {
                        budget.worlds = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --worlds".to_string())?;
                        i += 2;
                    }
                    "--depth" if i + 1 < rest.len() => {
                        budget.depth = Some(
                            rest[i + 1]
                                .parse()
                                .map_err(|_| "Invalid --depth".to_string())?,
                        );
                        i += 2;
                    }
                    "--registry" if i + 1 < rest.len() => {
                        reg_path = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--wizard" => {
                        wizard = true;
                        i += 1;
                    }
                    other => return Err(format!("Unknown option '{}'", other)),
                }
            }

            let reg = load_registry_or_empty(&reg_path);
            let default_opp = if reg
                .entries
                .get("mcts:ismcts-fast")
                .map_or(false, |e| e.status == "ready")
            {
                "mcts:ismcts-fast"
            } else {
                "heuristic"
            };

            let seats = if wizard {
                let options = available_playable_agents(&reg);
                println!("\n=== Set Up a Sueca Match ===");
                println!("Available agents:");
                for (idx, (id, desc)) in options.iter().enumerate() {
                    println!("  [{:>2}] {:<20} - {}", idx + 1, id, desc);
                }
                println!();
                let p0 = pick_agent_interactive("Seat P0 (Team 0)", "human", &options)?;
                let p2 =
                    pick_agent_interactive("Seat P2 (Partner on Team 0)", "heuristic", &options)?;
                let p1 =
                    pick_agent_interactive("Seat P1 (Opponent on Team 1)", default_opp, &options)?;
                let p3 =
                    pick_agent_interactive("Seat P3 (Opponent on Team 1)", default_opp, &options)?;
                let mp_ans = prompt_line(" Match points to win [ENTER = 4]: ")?;
                if !mp_ans.is_empty() {
                    if let Ok(v) = mp_ans.parse::<u64>() {
                        if v > 0 {
                            target_mp = Some(v);
                            games = None;
                        }
                    }
                }
                [p0, p1, p2, p3]
            } else {
                let my_seat = seat_opt.unwrap_or(0);
                let partner_seat = (my_seat + 2) % 4;
                let opp1_seat = (my_seat + 1) % 4;
                let opp2_seat = (my_seat + 3) % 4;

                let mut s = [
                    "heuristic".to_string(),
                    default_opp.to_string(),
                    "heuristic".to_string(),
                    default_opp.to_string(),
                ];
                s[my_seat] = "human".to_string();
                s[partner_seat] = partner_opt.unwrap_or_else(|| "heuristic".to_string());
                s[opp1_seat] = opp1_opt.unwrap_or_else(|| default_opp.to_string());
                s[opp2_seat] = opp2_opt.unwrap_or_else(|| default_opp.to_string());
                for idx in 0..4 {
                    if let Some(ref custom) = explicit_seats[idx] {
                        s[idx] = custom.clone();
                    }
                }
                s
            };

            run_play(
                PlayArgs {
                    seats,
                    target_mp,
                    games,
                    seed: seed.unwrap_or_else(clock_seed),
                    budget,
                },
                &reg,
            )
        }
        "smoke" => {
            if rest.is_empty() {
                return Err(
                    "Usage: sueca-arena smoke <agent_id> [--games N] [--seed S] [--time-ms T] [--iters N] [--worlds W] [--depth D]"
                        .to_string(),
                );
            }
            let agent_id = rest[0].clone();
            let mut games = 4u64;
            let mut seed = 42u64;
            let mut budget = SearchBudget::default();
            let mut reg_path = find_default_registry();
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--games" if i + 1 < rest.len() => {
                        games = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --games".to_string())?;
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        seed = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --seed".to_string())?;
                        i += 2;
                    }
                    "--time-ms" if i + 1 < rest.len() => {
                        budget.time_ms = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --time-ms".to_string())?;
                        i += 2;
                    }
                    "--iters" if i + 1 < rest.len() => {
                        budget.iters = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --iters".to_string())?;
                        i += 2;
                    }
                    "--worlds" if i + 1 < rest.len() => {
                        budget.worlds = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --worlds".to_string())?;
                        i += 2;
                    }
                    "--depth" if i + 1 < rest.len() => {
                        budget.depth = Some(
                            rest[i + 1]
                                .parse()
                                .map_err(|_| "Invalid --depth".to_string())?,
                        );
                        i += 2;
                    }
                    "--registry" if i + 1 < rest.len() => {
                        reg_path = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    other => return Err(format!("Unknown option '{}'", other)),
                }
            }
            let reg = load_registry_or_empty(&reg_path);
            let match_args = MatchArgs {
                seats: [
                    agent_id.clone(),
                    "random".to_string(),
                    agent_id,
                    "random".to_string(),
                ],
                games,
                duplicate: true,
                seed,
                budget,
                threads: 1,
                verbose: false,
                json: false,
                registry_path: reg_path,
            };
            run_match(match_args, &reg)
        }
        "match" => {
            let mut m = MatchArgs {
                seats: [
                    "heuristic".to_string(),
                    "random".to_string(),
                    "heuristic".to_string(),
                    "random".to_string(),
                ],
                games: 100,
                duplicate: false,
                seed: 42,
                budget: SearchBudget::default(),
                threads: 1,
                verbose: false,
                json: false,
                registry_path: find_default_registry(),
            };
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--p0" if i + 1 < rest.len() => {
                        m.seats[0] = rest[i + 1].clone();
                        i += 2;
                    }
                    "--p1" if i + 1 < rest.len() => {
                        m.seats[1] = rest[i + 1].clone();
                        i += 2;
                    }
                    "--p2" if i + 1 < rest.len() => {
                        m.seats[2] = rest[i + 1].clone();
                        i += 2;
                    }
                    "--p3" if i + 1 < rest.len() => {
                        m.seats[3] = rest[i + 1].clone();
                        i += 2;
                    }
                    "--team0" if i + 1 < rest.len() => {
                        m.seats[0] = rest[i + 1].clone();
                        m.seats[2] = rest[i + 1].clone();
                        i += 2;
                    }
                    "--team1" if i + 1 < rest.len() => {
                        m.seats[1] = rest[i + 1].clone();
                        m.seats[3] = rest[i + 1].clone();
                        i += 2;
                    }
                    "--games" if i + 1 < rest.len() => {
                        m.games = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --games".to_string())?;
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        m.seed = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --seed".to_string())?;
                        i += 2;
                    }
                    "--time-ms" if i + 1 < rest.len() => {
                        m.budget.time_ms = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --time-ms".to_string())?;
                        i += 2;
                    }
                    "--iters" if i + 1 < rest.len() => {
                        m.budget.iters = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --iters".to_string())?;
                        i += 2;
                    }
                    "--worlds" if i + 1 < rest.len() => {
                        m.budget.worlds = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --worlds".to_string())?;
                        i += 2;
                    }
                    "--depth" if i + 1 < rest.len() => {
                        m.budget.depth = Some(
                            rest[i + 1]
                                .parse()
                                .map_err(|_| "Invalid --depth".to_string())?,
                        );
                        i += 2;
                    }
                    "--threads" if i + 1 < rest.len() => {
                        m.threads = rest[i + 1]
                            .parse()
                            .map_err(|_| "Invalid --threads".to_string())?;
                        i += 2;
                    }
                    "--registry" if i + 1 < rest.len() => {
                        m.registry_path = PathBuf::from(&rest[i + 1]);
                        i += 2;
                    }
                    "--duplicate" => {
                        m.duplicate = true;
                        i += 1;
                    }
                    "--verbose" => {
                        m.verbose = true;
                        i += 1;
                    }
                    "--json" => {
                        m.json = true;
                        i += 1;
                    }
                    other => return Err(format!("Unknown option '{}'", other)),
                }
            }
            let reg = load_registry_or_empty(&m.registry_path);
            run_match(m, &reg)
        }
        other => Err(format!("Unknown subcommand '{}'. Use --help.", other)),
    }
}
