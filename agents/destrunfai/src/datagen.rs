//! Multi-threaded Rust Expert Iteration Self-Play Data Generator (`DestrunfAI`).
//!
//! Generates compact binary float32 rows of `617` floats (`2,468` bytes/sample):
//! - `[0..416]`: `features` (`FEAT_DIM = 416`)
//! - `[416..456]`: `policy_target` (`40` floats, MCTS / Î±Î¼-DDS search policy distribution)
//! - `[456..496]`: `legal_mask` (`40` floats, `1.0` if legal else `0.0`)
//! - `[496..616]`: `belief_target` (`3 x 40 = 120` floats, ground-truth hidden hands of left/partner/right)
//! - `[616]`: `value_bucket` (`0..=6` cast to `f32`, official match outcome bucket for mover's team)
//!
//! The standard generator mixes in a tactical partner. The human league also uses the Human
//! checkpoint, external agents, and varied public-information policies.

use std::fs::File;
use std::io::{BufRead, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use sueca_core::{card_beats, team_of, Card, CardSet, Deal, FastRng, GameState};
use sueca_protocol::{Agent, SearchBudget};

use sueca_arena::builtins::HeuristicAgent;
use sueca_arena::registry::AgentRegistry;

use crate::belief::{tactical_policy_move, BeliefState};
use crate::nn::{encode_features, outcome_to_bucket, SuecaNet, FEAT_DIM};
use crate::search::{DestrunfaiEngine, SearchParams};

pub const RECORD_FLOATS: usize = FEAT_DIM + 40 + 40 + 120 + 1; // 617 f32s

struct PendingSample {
    seat: u8,
    feat: [f32; FEAT_DIM],
    policy: [f32; 40],
    legal: [f32; 40],
    belief: [f32; 120],
}

impl PendingSample {
    fn from_state(state: &GameState, belief: &BeliefState, policy: [f32; 40]) -> Self {
        let seat = state.to_move;
        let mut feat = [0.0; FEAT_DIM];
        encode_features(belief, &mut feat);
        let mut legal = [0.0; 40];
        for card in state.legal_moves().iter() {
            legal[card.id() as usize] = 1.0;
        }
        let mut hidden = [0.0; 120];
        for relative in 1..=3 {
            for card in state.hands[(seat as usize + relative) % 4].iter() {
                hidden[(relative - 1) * 40 + card.id() as usize] = 1.0;
            }
        }
        Self {
            seat,
            feat,
            policy,
            legal,
            belief: hidden,
        }
    }

    fn append(&self, buffer: &mut Vec<f32>, points: [u8; 2]) {
        buffer.extend_from_slice(&self.feat);
        buffer.extend_from_slice(&self.policy);
        buffer.extend_from_slice(&self.legal);
        buffer.extend_from_slice(&self.belief);
        buffer.push(outcome_to_bucket(points[team_of(self.seat)]) as f32);
    }
}

/// Re-label completed human games with the expert policy, preserving the actual history
/// for the belief target and actual final outcome for the value target.
pub fn replay_datagen(
    input: impl BufRead,
    output: &Path,
    net: Arc<SuecaNet>,
) -> Result<(), String> {
    let mut params = SearchParams::datagen();
    params.human_aware = true;
    let mut engine = DestrunfaiEngine::new(params, Some(net), 0x5245504c4159);
    let mut rows = Vec::new();
    let mut games = 0;
    for line in input.lines() {
        let line = line.map_err(|e| e.to_string())?;
        let fields = line
            .split_whitespace()
            .map(str::parse::<u8>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "Invalid replay record")?;
        if fields.len() != 83 || fields[1] >= 4 || fields[2] != (fields[1] + 1) % 4 {
            return Err("Invalid replay header or move count".into());
        }
        let trump_card = Card::from_id(fields[0]).ok_or("Invalid trump card")?;
        let mut hands = [CardSet::EMPTY; 4];
        let mut seen = CardSet::EMPTY;
        let mut moves = Vec::with_capacity(40);
        for pair in fields[3..].chunks_exact(2) {
            let seat = pair[0];
            let card = Card::from_id(pair[1]).ok_or("Invalid replay card")?;
            if seat >= 4 || seen.contains(card) {
                return Err("Repeated card or invalid seat".into());
            }
            seen.insert(card);
            hands[seat as usize].insert(card);
            moves.push((seat, card));
        }
        if hands.iter().any(|hand| hand.len() != 10)
            || !hands[fields[1] as usize].contains(trump_card)
        {
            return Err("Invalid replay deal".into());
        }
        let deal = Deal {
            hands,
            trump_card,
            trump_owner: fields[1],
            first_leader: fields[2],
        };
        let mut state = GameState::from_deal(&deal);
        let mut beliefs = std::array::from_fn::<_, 4, _>(|seat| {
            BeliefState::new(
                seat as u8,
                trump_card,
                deal.trump_owner,
                deal.first_leader,
                hands[seat],
            )
        });
        engine.reseed(games as u64);
        let mut pending = Vec::with_capacity(40);
        for (seat, card) in moves {
            if seat != state.to_move || !state.legal_moves().contains(card) {
                return Err("Illegal replay move".into());
            }
            if state.legal_moves().len() > 1 {
                let (_, policy) = engine.search_with_policy(&beliefs[seat as usize], 0, 0.0);
                pending.push(PendingSample::from_state(
                    &state,
                    &beliefs[seat as usize],
                    policy,
                ));
            }
            state.play(card)?;
            for belief in &mut beliefs {
                belief.observe_play(seat, card);
            }
        }
        for sample in &pending {
            sample.append(&mut rows, state.points);
        }
        games += 1;
    }
    if games == 0 {
        return Err("No completed human replays".into());
    }
    let mut file = BufWriter::new(File::create(output).map_err(|e| e.to_string())?);
    for value in &rows {
        file.write_all(&value.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    file.flush().map_err(|e| e.to_string())?;
    println!(
        "[replay] {games} hands, {} decisions -> {}",
        rows.len() / RECORD_FLOATS,
        output.display()
    );
    Ok(())
}

pub fn run_datagen(
    out_path: &Path,
    num_games: usize,
    threads: usize,
    seed: u64,
    net: Option<Arc<SuecaNet>>,
    human_league: bool,
) -> Result<(), String> {
    let human_net = if human_league {
        Some(Arc::new(SuecaNet::load(Path::new(
            "agents/destrunfai/weights/destrunfai_human.szw",
        ))?))
    } else {
        None
    };
    let registry = if human_league {
        Some(Arc::new(AgentRegistry::load(Path::new(
            "agents/registry.toml",
        ))?))
    } else {
        None
    };
    let threads = threads.max(1).min(num_games.max(1));
    let per_thread = (num_games + threads - 1) / threads;
    let start = Instant::now();
    let completed = Arc::new(AtomicUsize::new(0));

    println!(
        "[datagen] Generating {} expert games across {} threads (neural_teacher={}) -> {}",
        num_games,
        threads,
        net.is_some(),
        out_path.display()
    );

    let all_chunks: Vec<Vec<f32>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);

        for tid in 0..threads {
            let g_start = tid * per_thread;
            let g_end = ((tid + 1) * per_thread).min(num_games);
            let count = g_end.saturating_sub(g_start);
            let net_clone = net.clone();
            let comp = completed.clone();
            let human_net = human_net.clone();
            let registry = registry.clone();
            let worker_seed =
                seed.wrapping_add((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

            handles.push(scope.spawn(move || -> Result<Vec<f32>, String> {
                let mut rng = FastRng::new(worker_seed);
                let params = SearchParams::datagen();
                let mut engines = [
                    DestrunfaiEngine::new(params, net_clone.clone(), worker_seed.wrapping_add(11)),
                    DestrunfaiEngine::new(params, net_clone.clone(), worker_seed.wrapping_add(22)),
                    DestrunfaiEngine::new(params, net_clone.clone(), worker_seed.wrapping_add(33)),
                    DestrunfaiEngine::new(params, net_clone, worker_seed.wrapping_add(44)),
                ];

                let mut human_partner = human_net.map(|model| {
                    let human_params = SearchParams {
                        human_aware: true,
                        ..params
                    };
                    DestrunfaiEngine::new(human_params, Some(model), worker_seed)
                });
                let mut external: Option<[Box<dyn Agent>; 2]> = None;
                let mut heuristics: [HeuristicAgent; 4] =
                    std::array::from_fn(|_| HeuristicAgent::new());

                // ~32 non-trivial decision states per game (skipping forced 1-legal-move plays)
                let mut buf: Vec<f32> = Vec::with_capacity(count * 32 * RECORD_FLOATS);
                let mut pending: Vec<PendingSample> = Vec::with_capacity(40);

                for local_idx in 0..count {
                    let gid = (g_start + local_idx) as u64;
                    let deal = Deal::random(&mut rng, (gid % 4) as u8);
                    let mut gs = GameState::from_deal(&deal);

                    // 25% Mixed-Partner League games: seat 2 (Team 0 partner) or seat 3 (Team 1 partner)
                    // plays pure fast tactical policy so the network learns robust general partnership play.
                    let league_tactical_seat: Option<u8> = if (gid % 4) == 3 {
                        Some(((gid / 4) % 4) as u8)
                    } else {
                        None
                    };

                    let roles = if human_league {
                        league_roles(gid)
                    } else {
                        let mut roles = [Role::Expert; 4];
                        if let Some(seat) = league_tactical_seat {
                            roles[seat as usize] = Role::Tactical;
                        }
                        roles
                    };
                    let mixed = roles.iter().any(|&r| r != Role::Expert);
                    if roles.contains(&Role::External(0)) && external.is_none() {
                        let registry = registry.as_ref().unwrap();
                        let ids = [
                            "mcts:ismcts-fast",
                            "gaips:rule",
                            "gse:cooperative",
                            "mcts:ismcts",
                        ];
                        external = Some([
                            registry.spawn_agent(ids[tid % ids.len()], worker_seed)?,
                            registry.spawn_agent(
                                ids[(tid + 1) % ids.len()],
                                worker_seed.wrapping_add(1),
                            )?,
                        ]);
                    }
                    for (seat, role) in roles.iter().enumerate() {
                        let init = |agent: &mut dyn Agent| {
                            agent.new_game(
                                gid,
                                seat as u8,
                                deal.trump_card,
                                deal.trump_owner,
                                deal.first_leader,
                                deal.hands[seat],
                            )
                        };
                        match role {
                            Role::External(i) => init(external.as_mut().unwrap()[*i].as_mut())?,
                            Role::Heuristic => init(&mut heuristics[seat])?,
                            _ => {}
                        }
                    }
                    let mut beliefs = [
                        BeliefState::new(
                            0,
                            deal.trump_card,
                            deal.trump_owner,
                            deal.first_leader,
                            deal.hands[0],
                        ),
                        BeliefState::new(
                            1,
                            deal.trump_card,
                            deal.trump_owner,
                            deal.first_leader,
                            deal.hands[1],
                        ),
                        BeliefState::new(
                            2,
                            deal.trump_card,
                            deal.trump_owner,
                            deal.first_leader,
                            deal.hands[2],
                        ),
                        BeliefState::new(
                            3,
                            deal.trump_card,
                            deal.trump_owner,
                            deal.first_leader,
                            deal.hands[3],
                        ),
                    ];

                    for s in 0..4usize {
                        engines[s].params.human_aware = human_league && mixed;
                        engines[s].reseed(
                            worker_seed
                                .wrapping_add(gid.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                                .wrapping_add(s as u64),
                        );
                    }

                    if let Some(engine) = &mut human_partner {
                        engine.reseed(worker_seed.wrapping_add(gid));
                    }
                    pending.clear();

                    while !gs.is_finished() {
                        let seat = gs.to_move;
                        let legal_set = gs.legal_moves();

                        let chosen = if legal_set.len() == 1 {
                            legal_set.lowest().unwrap()
                        } else if roles[seat as usize] != Role::Expert {
                            match roles[seat as usize] {
                                Role::External(i) => {
                                    external.as_mut().unwrap()[i].choose_move(SearchBudget {
                                        time_ms: 25,
                                        ..Default::default()
                                    })?
                                }
                                Role::Heuristic => {
                                    heuristics[seat as usize].choose_move(SearchBudget::default())?
                                }
                                Role::HumanPartner => {
                                    human_partner
                                        .as_mut()
                                        .unwrap()
                                        .search_with_policy(&beliefs[seat as usize], 0, 0.15)
                                        .0
                                }
                                role => style_move(role, &gs, &beliefs[seat as usize], &mut rng),
                            }
                        } else {
                            // Mild temperature exploration on tricks 1..=3 (`hand.len() >= 8`) for state diversity
                            let temp = if gs.trick_index < 3 { 0.35 } else { 0.0 };
                            let (mv, pol) = engines[seat as usize].search_with_policy(
                                &beliefs[seat as usize],
                                0,
                                temp,
                            );

                            pending.push(PendingSample::from_state(
                                &gs,
                                &beliefs[seat as usize],
                                pol,
                            ));
                            mv
                        };

                        gs.play(chosen)?;
                        for (observer, role) in roles.iter().enumerate() {
                            match role {
                                Role::External(i) => {
                                    external.as_mut().unwrap()[*i].on_play(seat, chosen)?
                                }
                                Role::Heuristic => heuristics[observer].on_play(seat, chosen)?,
                                _ => {}
                            }
                        }
                        for b in &mut beliefs {
                            b.observe_play(seat, chosen);
                        }
                    }

                    let out = gs.outcome().unwrap();
                    for (seat, role) in roles.iter().enumerate() {
                        let end = |agent: &mut dyn Agent| {
                            agent.on_game_end(
                                out.card_points[0],
                                out.card_points[1],
                                out.match_points[0],
                                out.match_points[1],
                            )
                        };
                        match role {
                            Role::External(i) => end(external.as_mut().unwrap()[*i].as_mut())?,
                            Role::Heuristic => end(&mut heuristics[seat])?,
                            _ => {}
                        }
                    }
                    for sample in &pending {
                        sample.append(&mut buf, out.card_points);
                    }

                    let done = comp.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % 500 == 0 || done == num_games {
                        let secs = start.elapsed().as_secs_f64().max(1e-3);
                        println!(
                            "[datagen] {}/{} games ({:.1} games/s)",
                            done,
                            num_games,
                            (done as f64) / secs
                        );
                    }
                }

                Ok(buf)
            }));
        }

        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| "Training worker panicked".to_string())?
            })
            .collect::<Result<Vec<_>, _>>()
    })?;

    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = File::create(out_path)
        .map_err(|e| format!("Failed creating '{}': {}", out_path.display(), e))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);

    let mut total_floats = 0usize;
    for chunk in &all_chunks {
        total_floats += chunk.len();
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(chunk.as_ptr() as *const u8, chunk.len() * 4) };
        writer
            .write_all(bytes)
            .map_err(|e| format!("Failed writing dataset: {}", e))?;
    }
    writer
        .flush()
        .map_err(|e| format!("Failed flushing dataset: {}", e))?;

    let total_samples = total_floats / RECORD_FLOATS;
    let secs = start.elapsed().as_secs_f64();
    println!(
        "[datagen] Done in {:.2}s! Saved {} decision samples ({:.1} MB) to {}",
        secs,
        total_samples,
        (total_floats * 4) as f64 / (1024.0 * 1024.0),
        out_path.display()
    );
    Ok(())
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Role {
    Expert,
    HumanPartner,
    External(usize),
    Heuristic,
    Tactical,
    Lowest,
    Conservative,
    Aggressive,
    Noisy,
}

fn league_roles(game: u64) -> [Role; 4] {
    let mut roles = [Role::Expert; 4];
    let seat = ((game / 20) % 4) as usize;
    match game % 20 {
        0..=9 => {}
        10..=14 => {
            roles[seat] = Role::External(0);
            roles[(seat + 2) % 4] = Role::External(1);
        }
        15 => roles[seat] = Role::HumanPartner,
        16 => roles[seat] = Role::Heuristic,
        17 => roles[seat] = Role::Tactical,
        18 => {
            roles[seat] = Role::Lowest;
            roles[(seat + 2) % 4] = Role::Heuristic;
        }
        _ => {
            roles[seat] =
                [Role::Conservative, Role::Aggressive, Role::Noisy][((game / 20) % 3) as usize];
            roles[(seat + 2) % 4] = Role::HumanPartner;
        }
    }
    roles
}

fn style_move(role: Role, state: &GameState, belief: &BeliefState, rng: &mut FastRng) -> Card {
    let legal = state.legal_moves();
    let tactical = || {
        tactical_policy_move(
            &state.hands,
            state.to_move,
            state.trump_suit,
            belief.played_all,
            &belief.trick_cards,
            &belief.trick_seats,
            belief.trick_len,
        )
    };
    match role {
        Role::Lowest => legal.lowest().unwrap(),
        Role::Conservative => {
            if rng.gen_range(4) == 0 {
                legal
                    .iter()
                    .min_by_key(|c| (c.suit() == state.trump_suit, c.points(), c.rank()))
                    .unwrap()
            } else {
                tactical()
            }
        }
        Role::Aggressive => {
            if let Some(led) = state.led_suit() {
                let mut winning = belief.trick_cards[0];
                for &card in &belief.trick_cards[1..belief.trick_len as usize] {
                    if card_beats(card, winning, led, state.trump_suit) {
                        winning = card;
                    }
                }
                legal
                    .iter()
                    .filter(|&c| card_beats(c, winning, led, state.trump_suit))
                    .max_by_key(|c| (c.points(), c.rank()))
                    .unwrap_or_else(tactical)
            } else {
                legal.iter().max_by_key(|c| (c.points(), c.rank())).unwrap()
            }
        }
        Role::Noisy if rng.gen_range(4) == 0 => legal
            .iter()
            .nth(rng.gen_range(legal.len() as usize))
            .unwrap(),
        _ => tactical(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_league_covers_roles_and_seats() {
        let mut categories = [0; 4];
        let mut weakest_seats = [0; 4];
        for game in 0..240 {
            let roles = league_roles(game);
            assert!(roles.contains(&Role::Expert));
            if roles.iter().all(|role| *role == Role::Expert) {
                categories[0] += 1;
            } else if roles.contains(&Role::External(0)) {
                categories[1] += 1;
                assert!(roles.contains(&Role::External(1)));
            } else if roles.iter().filter(|&&role| role != Role::Expert).count() == 1 {
                categories[2] += 1;
            } else {
                categories[3] += 1;
            }
            for (seat, role) in roles.iter().enumerate() {
                if *role == Role::Lowest {
                    weakest_seats[seat] += 1;
                }
            }
        }
        assert_eq!(categories, [120, 60, 36, 24]);
        assert_eq!(weakest_seats, [3; 4]);
    }
}
