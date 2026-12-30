//! Hybrid search for DestrunfAI. Early tricks use information-set MCTS with
//! neural priors; late tricks use sampled double-dummy and alpha-mu search.
//! Both searches draw hidden hands consistent with the public history.

#[cfg(target_arch = "wasm32")]
use crate::wasm::Instant;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use sueca_core::{team_of, Card, CardSet, FastRng};

use crate::belief::{tactical_policy_move, BeliefState};
use crate::dds::{
    prune_equivalent_zero_point_cards, utility_for_team, utility_team0, DdsSolver, DdsState,
};
use crate::nn::{encode_features, SuecaNet, FEAT_DIM};

#[derive(Copy, Clone, Debug, Default)]
pub struct MoveLimits {
    pub time_ms: u64,
    pub iters: usize,
    pub worlds: usize,
    pub depth: Option<u32>,
}

#[derive(Copy, Clone, Debug)]
pub struct SearchParams {
    pub default_time_ms: u64,
    pub late_worlds: usize,
    pub root_dds_tricks: u32,
    pub leaf_dds_tricks: u32,
    pub max_mcts_iters: usize,
    pub alpha_mu_max_tricks: u32,
    pub human_aware: bool,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self::flagship()
    }
}

impl SearchParams {
    /// Unified flagship `destrunfai` configuration (adapts automatically when `--time-ms` / `--iters` / `--worlds` / `--depth` are passed).
    pub const fn flagship() -> Self {
        Self {
            default_time_ms: 200,
            late_worlds: 160,
            root_dds_tricks: 6,
            leaf_dds_tricks: 4,
            max_mcts_iters: 16_000,
            alpha_mu_max_tricks: 5,
            human_aware: false,
        }
    }

    /// Fast teacher configuration for multi-threaded offline self-play data generation.
    #[cfg(not(target_arch = "wasm32"))]
    pub const fn datagen() -> Self {
        Self {
            default_time_ms: 25,
            late_worlds: 24,
            root_dds_tricks: 5,
            leaf_dds_tricks: 3,
            max_mcts_iters: 320,
            alpha_mu_max_tricks: 4,
            human_aware: false,
        }
    }
}

pub struct DestrunfaiEngine {
    pub params: SearchParams,
    pub net: Option<Arc<SuecaNet>>,
    dds: DdsSolver,
    rng: FastRng,
}

impl DestrunfaiEngine {
    pub fn new(params: SearchParams, net: Option<Arc<SuecaNet>>, seed: u64) -> Self {
        let tt_bits = if params.default_time_ms >= 35 { 20 } else { 18 };
        Self {
            params,
            net,
            dds: DdsSolver::new(tt_bits),
            rng: FastRng::new(seed),
        }
    }

    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.rng = FastRng::new(seed);
        self.dds.clear_tt();
    }

    #[allow(dead_code)]
    pub fn search(&mut self, belief: &BeliefState, requested_time_ms: u64) -> Card {
        self.search_with_limits(
            belief,
            MoveLimits {
                time_ms: requested_time_ms,
                ..Default::default()
            },
        )
    }

    pub fn search_with_limits(&mut self, belief: &BeliefState, limits: MoveLimits) -> Card {
        let (card, _) = self.search_with_policy_and_limits(belief, limits, 0.0);
        card
    }

    /// Runs search and also returns the normalized target policy distribution `[f32; 40]`
    /// over all legal moves (used for AlphaZero / Expert Iteration self-play training).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn search_with_policy(
        &mut self,
        belief: &BeliefState,
        requested_time_ms: u64,
        explore_temp: f32,
    ) -> (Card, [f32; 40]) {
        self.search_with_policy_and_limits(
            belief,
            MoveLimits {
                time_ms: requested_time_ms,
                ..Default::default()
            },
            explore_temp,
        )
    }

    pub fn search_with_policy_and_limits(
        &mut self,
        belief: &BeliefState,
        limits: MoveLimits,
        explore_temp: f32,
    ) -> (Card, [f32; 40]) {
        let legal = belief.legal_moves();
        let mut policy = [0.0f32; 40];
        if legal.len() <= 1 {
            let only = legal.lowest().unwrap();
            policy[only.id() as usize] = 1.0;
            return (only, policy);
        }

        // When an explicit iteration cap is specified with `time_ms == 0`, allow enough
        // wall-clock headroom (5,000 ms) so the exact iteration count governs termination.
        let budget_ms = if limits.time_ms > 0 {
            limits.time_ms
        } else if limits.iters > 0 {
            5_000
        } else {
            self.params.default_time_ms
        };
        let now = Instant::now();
        let deadline = now + Duration::from_millis(budget_ms);
        // Share transposition entries across sampled worlds within a move.
        self.dds.clear_tt();

        // Reuse root policy and belief predictions throughout the search.
        let root_nn = self.net.as_ref().map(|n| {
            let mut feat = [0.0f32; FEAT_DIM];
            encode_features(belief, &mut feat);
            n.evaluate(&feat, true)
        });
        let belief_logits_ref = root_nn.as_ref().map(|ev| &ev.belief_logits);

        let conservative_endgame =
            self.params.human_aware && budget_ms >= 150 && limits.depth.is_none();
        let root_dds = if conservative_endgame {
            self.params.root_dds_tricks.min(4)
        } else {
            self.params.root_dds_tricks
        };
        let eff_root_dds = limits.depth.map_or(root_dds, |d| root_dds.min(d));
        let eff_leaf_dds = limits.depth.map_or(self.params.leaf_dds_tricks, |d| {
            self.params.leaf_dds_tricks.min(d)
        });
        // Adapt Î±Î¼(Î¼=2) trick threshold automatically to the active wall-clock budget
        let adaptive_alpha_mu = if budget_ms >= 150 && !conservative_endgame {
            self.params.alpha_mu_max_tricks
        } else {
            self.params.alpha_mu_max_tricks.min(4)
        };
        let eff_alpha_mu = limits
            .depth
            .map_or(adaptive_alpha_mu, |d| adaptive_alpha_mu.min(d));

        let my_cards_left = belief.my_hand.len();
        let root_logits = root_nn.as_ref().map(|ev| &ev.policy_logits);
        let (best_card, raw_policy) = if eff_root_dds > 0 && my_cards_left <= eff_root_dds {
            let mu2_deadline = now + Duration::from_millis((budget_ms * 72 / 100).max(1));
            self.search_alpha_mu_dds(
                belief,
                legal,
                belief_logits_ref,
                root_logits,
                eff_alpha_mu,
                budget_ms,
                limits,
                mu2_deadline,
                deadline,
            )
        } else {
            self.search_guided_ismcts(
                belief,
                legal,
                belief_logits_ref,
                root_logits,
                eff_leaf_dds,
                limits,
                deadline,
            )
        };

        // Expand equivalent root card probabilities evenly or assign to legal policy
        policy = raw_policy;

        if explore_temp > 1e-3 {
            // Sample proportional to `policy^(1/temp)` during early self-play exploration
            let mut weights = [0.0f64; 40];
            let mut w_sum = 0.0f64;
            let inv_t = (1.0 / explore_temp) as f64;
            for c in legal.iter() {
                let p = (policy[c.id() as usize] as f64).max(1e-4).powf(inv_t);
                weights[c.id() as usize] = p;
                w_sum += p;
            }
            if w_sum > 0.0 {
                let mut r = ((self.rng.next_u64() as f64) / (u64::MAX as f64)) * w_sum;
                for c in legal.iter() {
                    let w = weights[c.id() as usize];
                    if r <= w {
                        return (c, policy);
                    }
                    r -= w;
                }
            }
        }

        (best_card, policy)
    }

    fn draw_worlds(
        &mut self,
        belief: &BeliefState,
        k: usize,
        belief_logits: Option<&[[f32; 40]; 3]>,
        strict_world_cap: bool,
    ) -> Vec<([CardSet; 4], f64)> {
        if strict_world_cap {
            belief.sample_exact_k_posterior_worlds(
                k,
                belief_logits,
                &mut self.rng,
                self.params.human_aware,
            )
        } else {
            let reserve = if self.params.human_aware { k / 5 } else { 0 };
            let mut worlds = belief.sample_mcmc_worlds(
                k - reserve,
                belief_logits,
                &mut self.rng,
                self.params.human_aware,
            );
            if reserve > 0 {
                let reserve_mass = reserve as f64 / k as f64;
                for (_, weight) in &mut worlds {
                    *weight *= 1.0 - reserve_mass;
                }
                for _ in 0..reserve {
                    worlds.push((
                        belief.sample_consistent_hands(&mut self.rng),
                        1.0 / k as f64,
                    ));
                }
                // Avoid evaluating only the posterior pool when the deadline cuts search short.
                for i in (1..worlds.len()).rev() {
                    worlds.swap(i, self.rng.gen_range(i + 1));
                }
            }
            worlds
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_alpha_mu_dds(
        &mut self,
        belief: &BeliefState,
        legal: CardSet,
        belief_logits: Option<&[[f32; 40]; 3]>,
        root_nn_logits: Option<&[f32; 40]>,
        eff_alpha_mu: u32,
        budget_ms: u64,
        limits: MoveLimits,
        mu2_deadline: Instant,
        deadline: Instant,
    ) -> (Card, [f32; 40]) {
        let my_cards_left = belief.my_hand.len();
        let base_late_worlds = if budget_ms >= 150 {
            self.params.late_worlds
        } else if budget_ms >= 60 {
            self.params.late_worlds.min(96)
        } else {
            self.params.late_worlds.min(48)
        };
        let target_worlds = if limits.worlds > 0 {
            limits.worlds
        } else if limits.iters > 0 {
            (limits.iters / (legal.len().max(1) as usize)).max(1)
        } else {
            match my_cards_left {
                6 | 5 => base_late_worlds,
                4 => (base_late_worlds * 3 / 2).max(48),
                _ => (base_late_worlds * 2).max(64),
            }
        };

        let worlds = self.draw_worlds(
            belief,
            target_worlds,
            belief_logits,
            limits.worlds > 0 || limits.iters > 0,
        );
        let my_seat = belief.my_seat;
        let my_team = team_of(my_seat);

        // When neural signaling is active on early discards we keep non-adjacent ranks;
        // adjacent zero-point ranks can be merged during double-dummy search.
        let root_candidates = prune_publicly_equivalent_root_moves(belief, legal);
        if root_candidates.len() == 1 {
            let only = root_candidates.lowest().unwrap();
            let mut pol = [0.0f32; 40];
            pol[only.id() as usize] = 1.0;
            return (only, pol);
        }
        let mut cands: Vec<Card> = root_candidates.iter().collect();

        // Try moves with high neural or tactical priors first to tighten pruning bounds.
        let pref = tactical_policy_move(
            &[
                if my_seat == 0 {
                    belief.my_hand
                } else {
                    CardSet::EMPTY
                },
                if my_seat == 1 {
                    belief.my_hand
                } else {
                    CardSet::EMPTY
                },
                if my_seat == 2 {
                    belief.my_hand
                } else {
                    CardSet::EMPTY
                },
                if my_seat == 3 {
                    belief.my_hand
                } else {
                    CardSet::EMPTY
                },
            ],
            my_seat,
            belief.trump_suit,
            belief.played_all,
            &belief.trick_cards,
            &belief.trick_seats,
            belief.trick_len,
        );
        if let Some(logits) = root_nn_logits {
            let probs = masked_softmax40(logits, root_candidates);
            cands.sort_by(|&a, &b| {
                let sa = probs[a.id() as usize] + if a == pref { 0.45 } else { 0.0 };
                let sb = probs[b.id() as usize] + if b == pref { 0.45 } else { 0.0 };
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
        } else if let Some(pos) = cands.iter().position(|&c| c == pref) {
            cands.swap(0, pos);
        }

        let do_mu2 = my_cards_left >= 2 && my_cards_left <= eff_alpha_mu && limits.iters == 0;

        if do_mu2 {
            // Precompute per-world mathematical upper bounds for exact Pareto / Branch-and-Bound pruning.
            let world_ubs: Vec<f64> = worlds
                .iter()
                .map(|&(_, w)| {
                    let max_my_pts = 120 - belief.pts[1 - my_team];
                    w * (utility_team0(max_my_pts) as f64)
                })
                .collect();
            let mut suffix_ub = vec![0.0f64; worlds.len() + 1];
            for idx in (0..worlds.len()).rev() {
                suffix_ub[idx] = suffix_ub[idx + 1] + world_ubs[idx];
            }

            let mut move_totals = vec![f64::NEG_INFINITY; cands.len()];
            let mut best_so_far = f64::NEG_INFINITY;
            let mut timed_out = false;

            for (m_idx, &root_card) in cands.iter().enumerate() {
                if Instant::now() >= mu2_deadline {
                    timed_out = true;
                    break;
                }

                let mut partitions: HashMap<u64, Vec<(DdsState, f64)>> = HashMap::new();
                let mut terminal_val_sum = 0.0f64;
                let mut optimistic_running = suffix_ub[0];
                let mut pruned_early = false;

                for (w_idx, &(hands, w)) in worlds.iter().enumerate() {
                    if (w_idx & 7) == 7 && Instant::now() >= mu2_deadline {
                        timed_out = true;
                        break;
                    }
                    let root_state = make_dds_state(belief, hands);
                    let mut st = root_state.apply(root_card);
                    let mut obs_key: u64 = 1;

                    while !st.is_terminal() && st.to_move != my_seat {
                        let best_resp = self.dds.solve_best_move(&st);
                        obs_key = (obs_key << 6) | ((best_resp.id() as u64) + 1);
                        st = st.apply(best_resp);
                    }

                    // Tighten upper bound for this world now that intermediate trick points may have been won by opponents.
                    let tighter_max_pts = 120 - st.pts[1 - my_team];
                    let tighter_ub = w * (utility_team0(tighter_max_pts) as f64);
                    optimistic_running -= world_ubs[w_idx] - tighter_ub;

                    if st.is_terminal() {
                        let u = w * (utility_for_team(st.pts, my_team) as f64);
                        terminal_val_sum += u;
                        optimistic_running -= tighter_ub - u;
                    } else {
                        partitions.entry(obs_key).or_default().push((st, w));
                    }

                    // Exact Branch-and-Bound cutoff across worlds.
                    if m_idx > 0 && optimistic_running <= best_so_far - 1e-6 {
                        pruned_early = true;
                        break;
                    }
                }

                if timed_out {
                    break;
                }
                if pruned_early {
                    move_totals[m_idx] = best_so_far - 100.0;
                    continue;
                }

                let mut part_sum = terminal_val_sum;
                for (_obs, part_worlds) in partitions {
                    let next_legal = part_worlds[0].0.legal_moves();
                    if next_legal.len() == 1 {
                        let only = next_legal.lowest().unwrap();
                        for (st, w) in part_worlds {
                            let nxt = st.apply(only);
                            let v_t0 = self.dds.solve_value(&nxt);
                            let v_me = if my_team == 0 { v_t0 } else { -v_t0 };
                            part_sum += w * (v_me as f64);
                        }
                    } else {
                        let next_cands: Vec<Card> = next_legal.iter().collect();
                        let mut next_scores = vec![0.0f64; next_cands.len()];
                        for (st, w) in part_worlds {
                            for (ni, &nc) in next_cands.iter().enumerate() {
                                let nxt = st.apply(nc);
                                let v_t0 = self.dds.solve_value(&nxt);
                                let v_me = if my_team == 0 { v_t0 } else { -v_t0 };
                                next_scores[ni] += w * (v_me as f64);
                            }
                        }
                        let best_part_score =
                            next_scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
                        part_sum += best_part_score;
                    }
                }

                move_totals[m_idx] = part_sum;
                if part_sum > best_so_far {
                    best_so_far = part_sum;
                }
            }

            if !timed_out {
                return scores_to_choice_and_policy(&cands, &move_totals);
            }
        }

        self.finish_mu1_dds(belief, &cands, &worlds, limits, deadline)
    }

    fn finish_mu1_dds(
        &mut self,
        belief: &BeliefState,
        cands: &[Card],
        worlds: &[([CardSet; 4], f64)],
        limits: MoveLimits,
        deadline: Instant,
    ) -> (Card, [f32; 40]) {
        let my_team = team_of(belief.my_seat);
        let mut totals = vec![0.0f64; cands.len()];
        let mut sq_totals = vec![0.0f64; cands.len()];
        let mut w_per_cand = vec![0.0f64; cands.len()];
        let mut active = vec![true; cands.len()];
        let min_worlds_before_clock = if limits.time_ms > 0 { 1 } else { 16 };
        let mut evals_done = 0usize;

        for (w_idx, &(hands, w)) in worlds.iter().enumerate() {
            if w_idx >= min_worlds_before_clock && Instant::now() >= deadline {
                break;
            }
            if limits.iters > 0 && evals_done >= limits.iters {
                break;
            }
            // Anytime racing elimination after 28 unbiased shuffled posterior worlds:
            // prune moves trailing the leader by > 260 utility pts (> 1.3 match pts / game)
            if w_idx == 28 && cands.len() > 2 {
                let mut best_mean = f64::NEG_INFINITY;
                for ci in 0..cands.len() {
                    if w_per_cand[ci] > 0.0 {
                        best_mean = best_mean.max(totals[ci] / w_per_cand[ci]);
                    }
                }
                for ci in 0..cands.len() {
                    if w_per_cand[ci] > 0.0 && (totals[ci] / w_per_cand[ci]) < best_mean - 260.0 {
                        active[ci] = false;
                    }
                }
            }
            let st = make_dds_state(belief, hands);
            for (ci, &card) in cands.iter().enumerate() {
                if !active[ci] {
                    continue;
                }
                let nxt = st.apply(card);
                let v_t0 = self.dds.solve_value(&nxt);
                let v_me = (if my_team == 0 { v_t0 } else { -v_t0 }) as f64;
                totals[ci] += w * v_me;
                sq_totals[ci] += w * v_me * v_me;
                w_per_cand[ci] += w;
                evals_done += 1;
            }
        }

        let mut adj_scores = vec![0.0f64; cands.len()];
        for ci in 0..cands.len() {
            let inv_w = if w_per_cand[ci] > 0.0 {
                1.0 / w_per_cand[ci]
            } else {
                1.0
            };
            let mean = totals[ci] * inv_w;
            let var = (sq_totals[ci] * inv_w - mean * mean).max(0.0);
            adj_scores[ci] = mean - 0.015 * var.sqrt();
        }
        scores_to_choice_and_policy(cands, &adj_scores)
    }

    /// Information-set MCTS with neural priors and double-dummy leaf evaluation.
    #[allow(clippy::too_many_arguments)]
    fn search_guided_ismcts(
        &mut self,
        belief: &BeliefState,
        legal: CardSet,
        belief_logits: Option<&[[f32; 40]; 3]>,
        root_nn_logits: Option<&[f32; 40]>,
        eff_leaf_dds: u32,
        limits: MoveLimits,
        deadline: Instant,
    ) -> (Card, [f32; 40]) {
        // Always collapse provably adjacent 0-point equivalents so MCTS visits are never diluted.
        let root_cands = prune_publicly_equivalent_root_moves(belief, legal);
        if root_cands.len() == 1 {
            let only = root_cands.lowest().unwrap();
            let mut pol = [0.0f32; 40];
            pol[only.id() as usize] = 1.0;
            return (only, pol);
        }

        let pool_size = if limits.worlds > 0 {
            limits.worlds
        } else {
            128
        };
        let world_pool = self.draw_worlds(belief, pool_size, belief_logits, limits.worlds > 0);
        let mut cdf = Vec::with_capacity(world_pool.len());
        let mut acc = 0.0f64;
        for &(_, w) in &world_pool {
            acc += w;
            cdf.push(acc);
        }

        // Precompute root neural softmax priors if `SuecaNet` is present
        let root_nn_priors = root_nn_logits.map(|logits| masked_softmax40(logits, root_cands));

        let max_iters = if limits.iters > 0 {
            limits.iters
        } else {
            self.params.max_mcts_iters
        };
        let min_iters_before_clock = if limits.time_ms > 0 { 1 } else { 64 };
        let clock_mask = if limits.time_ms > 0 && limits.time_ms <= 15 {
            3usize
        } else {
            31usize
        };

        let mut nodes: Vec<IsNode> = Vec::with_capacity(max_iters.min(8192) + 2);
        nodes.push(IsNode::new(0, Card::from_id(0).unwrap(), belief.to_move));

        for iter in 0..max_iters {
            if iter >= min_iters_before_clock
                && (iter & clock_mask) == 0
                && Instant::now() >= deadline
            {
                break;
            }

            let u = (self.rng.next_u64() as f64) / (u64::MAX as f64);
            let w_idx = cdf
                .binary_search_by(|probe| probe.partial_cmp(&u).unwrap())
                .unwrap_or_else(|e| e.min(world_pool.len() - 1));
            let hands = world_pool[w_idx].0;

            let mut st = make_dds_state(belief, hands);
            // Track lightweight BeliefState view only when `self.net.is_some()` so leaf NN evaluation
            // sees exact public history + `st.to_move`'s hand without leaking other players' hidden cards.
            let mut sim_played_by = belief.played_by;
            let mut sim_void_mask = belief.void_mask;
            let mut sim_trump_played = belief.trump_played;
            let mut sim_tricks_done = belief.history.len() as u8;
            let mut played_all = belief.played_all;

            let mut node_idx = 0usize;
            let mut path = Vec::with_capacity(28);
            path.push(0usize);
            let mut expanded_leaf = false;

            while !st.is_terminal() && st.tricks_remaining() > eff_leaf_dds {
                let cur_legal = if node_idx == 0 {
                    root_cands
                } else {
                    st.legal_moves()
                };

                let pref_card = tactical_policy_move(
                    &st.hands,
                    st.to_move,
                    st.trump_suit,
                    played_all,
                    &st.trick_cards,
                    &st.trick_seats,
                    st.trick_len,
                );

                let mut untried: Option<Card> = None;
                if node_idx == 0 {
                    if let Some(ref np) = root_nn_priors {
                        // Expand highest-prior untried root move first.
                        let mut best_p = -1.0f32;
                        for c in cur_legal.iter() {
                            if nodes[0].find_child(c, &nodes).is_none() {
                                let p = np[c.id() as usize];
                                if p > best_p {
                                    best_p = p;
                                    untried = Some(c);
                                }
                            }
                        }
                    }
                }
                if untried.is_none() {
                    if cur_legal.contains(pref_card)
                        && nodes[node_idx].find_child(pref_card, &nodes).is_none()
                    {
                        untried = Some(pref_card);
                    } else {
                        for c in cur_legal.iter() {
                            if nodes[node_idx].find_child(c, &nodes).is_none() {
                                untried = Some(c);
                                break;
                            }
                        }
                    }
                }

                let children_snapshot = nodes[node_idx].children.clone();
                for &ch_idx in &children_snapshot {
                    if cur_legal.contains(nodes[ch_idx].move_card) {
                        nodes[ch_idx].avails += 1;
                    }
                }

                if let Some(expand_card) = untried {
                    let heur_prior = compute_move_prior(&st, cur_legal, expand_card, pref_card);
                    let prior = if node_idx == 0 {
                        if let Some(ref np) = root_nn_priors {
                            0.28 * (np[expand_card.id() as usize] as f64) + 0.72 * heur_prior
                        } else {
                            heur_prior
                        }
                    } else if let Some(ref cached_logits) = nodes[node_idx].nn_logits {
                        let probs = masked_softmax40(cached_logits, cur_legal);
                        let nn_p = probs[expand_card.id() as usize] as f64;
                        0.28 * nn_p + 0.72 * heur_prior
                    } else {
                        heur_prior
                    };

                    let new_idx = nodes.len();
                    let mut child = IsNode::new(node_idx, expand_card, st.to_move);
                    child.prior = prior;
                    child.avails = 1;
                    nodes.push(child);
                    nodes[node_idx].children.push(new_idx);

                    record_sim_step(
                        &st,
                        expand_card,
                        belief.trump_card,
                        &mut played_all,
                        &mut sim_played_by,
                        &mut sim_void_mask,
                        &mut sim_trump_played,
                        &mut sim_tricks_done,
                    );
                    st = st.apply(expand_card);
                    node_idx = new_idx;
                    path.push(node_idx);
                    expanded_leaf = true;
                    break;
                }

                let mut best_child = children_snapshot[0];
                let mut best_puct = f64::NEG_INFINITY;
                for &ch_idx in &children_snapshot {
                    let ch = &nodes[ch_idx];
                    if !cur_legal.contains(ch.move_card) {
                        continue;
                    }
                    let q = if ch.visits > 0 {
                        ch.value_sum / (ch.visits as f64)
                    } else {
                        0.0
                    };
                    let u_term =
                        1.35 * ch.prior * ((ch.avails as f64).sqrt() / (1.0 + ch.visits as f64));
                    let score = q + u_term;
                    if score > best_puct {
                        best_puct = score;
                        best_child = ch_idx;
                    }
                }

                let chosen_card = nodes[best_child].move_card;
                record_sim_step(
                    &st,
                    chosen_card,
                    belief.trump_card,
                    &mut played_all,
                    &mut sim_played_by,
                    &mut sim_void_mask,
                    &mut sim_trump_played,
                    &mut sim_tricks_done,
                );
                st = st.apply(chosen_card);
                node_idx = best_child;
                path.push(node_idx);
            }

            // Evaluate the leaf from Team 0's perspective.
            let norm_t0 = if st.is_terminal() {
                (utility_for_team(st.pts, 0) as f64) / 430.0
            } else if eff_leaf_dds > 0 && st.tricks_remaining() <= eff_leaf_dds {
                (self.dds.solve_value(&st) as f64) / 430.0
            } else if let Some(ref net) = self.net {
                // Cache policy logits for later expansions of this node.
                let mover = st.to_move;
                let leaf_view = build_leaf_view(
                    belief,
                    &st,
                    mover,
                    played_all,
                    &sim_played_by,
                    &sim_void_mask,
                    sim_trump_played,
                    sim_tricks_done,
                );
                let (p_logits, exp_util_mover) = net.evaluate_pv(&leaf_view);
                if expanded_leaf && nodes[node_idx].nn_logits.is_none() {
                    nodes[node_idx].nn_logits = Some(Box::new(p_logits));
                }
                let nn_t0 = if team_of(mover) == 0 {
                    exp_util_mover as f64
                } else {
                    -(exp_util_mover as f64)
                };

                // Roll out to the double-dummy search horizon.
                while !st.is_terminal() && st.tricks_remaining() > eff_leaf_dds {
                    let mv = tactical_policy_move(
                        &st.hands,
                        st.to_move,
                        st.trump_suit,
                        played_all,
                        &st.trick_cards,
                        &st.trick_seats,
                        st.trick_len,
                    );
                    played_all.insert(mv);
                    st = st.apply(mv);
                }
                let dds_t0 = if st.is_terminal() {
                    utility_for_team(st.pts, 0) as f64
                } else {
                    self.dds.solve_value(&st) as f64
                };
                (0.95 * dds_t0 + 0.05 * nn_t0) / 430.0
            } else {
                while !st.is_terminal() && st.tricks_remaining() > eff_leaf_dds {
                    let mv = tactical_policy_move(
                        &st.hands,
                        st.to_move,
                        st.trump_suit,
                        played_all,
                        &st.trick_cards,
                        &st.trick_seats,
                        st.trick_len,
                    );
                    played_all.insert(mv);
                    st = st.apply(mv);
                }
                let util_t0 = if st.is_terminal() {
                    utility_for_team(st.pts, 0)
                } else {
                    self.dds.solve_value(&st)
                };
                (util_t0 as f64) / 430.0
            };

            for &idx in &path {
                nodes[idx].visits += 1;
                let mover_t = team_of(nodes[idx].actor_seat);
                let v = if mover_t == 0 { norm_t0 } else { -norm_t0 };
                nodes[idx].value_sum += v;
            }
        }

        let root_children = &nodes[0].children;
        let total_visits: u32 = root_children.iter().map(|&ci| nodes[ci].visits).sum();
        let max_visits = root_children
            .iter()
            .map(|&ci| nodes[ci].visits)
            .max()
            .unwrap_or(1);

        let mut pol = [0.0f32; 40];
        if total_visits > 0 {
            for &ci in root_children {
                let ch = &nodes[ci];
                pol[ch.move_card.id() as usize] = (ch.visits as f32) / (total_visits as f32);
            }
        }

        let mut best_card = root_cands.lowest().unwrap();
        let mut best_score = f64::NEG_INFINITY;
        for &ci in root_children {
            let ch = &nodes[ci];
            if ch.visits == 0 {
                continue;
            }
            let q = ch.value_sum / (ch.visits as f64);
            let score = q + 0.15 * ((ch.visits as f64) / (max_visits as f64));
            if score > best_score {
                best_score = score;
                best_card = ch.move_card;
            }
        }

        (best_card, pol)
    }
}

struct IsNode {
    #[allow(dead_code)]
    parent: usize,
    move_card: Card,
    actor_seat: u8,
    visits: u32,
    avails: u32,
    value_sum: f64,
    prior: f64,
    nn_logits: Option<Box<[f32; 40]>>,
    children: Vec<usize>,
}

impl IsNode {
    fn new(parent: usize, move_card: Card, actor_seat: u8) -> Self {
        Self {
            parent,
            move_card,
            actor_seat,
            visits: 0,
            avails: 0,
            value_sum: 0.0,
            prior: 0.25,
            nn_logits: None,
            children: Vec::new(),
        }
    }

    fn find_child(&self, card: Card, arena: &[IsNode]) -> Option<usize> {
        self.children
            .iter()
            .copied()
            .find(|&ci| arena[ci].move_card == card)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn record_sim_step(
    st: &DdsState,
    card: Card,
    trump_card: Card,
    played_all: &mut CardSet,
    played_by: &mut [CardSet; 4],
    void_mask: &mut [u8; 4],
    trump_played: &mut bool,
    tricks_done: &mut u8,
) {
    let seat = st.to_move as usize;
    played_all.insert(card);
    played_by[seat].insert(card);
    if card == trump_card {
        *trump_played = true;
    }
    if st.trick_len > 0 {
        let led = st.trick_cards[0].suit();
        if card.suit() != led {
            void_mask[seat] |= 1u8 << (led as u8);
        }
    }
    if st.trick_len == 3 {
        *tricks_done += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_leaf_view(
    root_belief: &BeliefState,
    st: &DdsState,
    mover: u8,
    played_all: CardSet,
    played_by: &[CardSet; 4],
    void_mask: &[u8; 4],
    trump_played: bool,
    tricks_done: u8,
) -> BeliefState {
    // Construct lightweight public + mover's-own-hand view (zero hidden info leak)
    let mut dummy_hist = Vec::new();
    dummy_hist.resize(
        tricks_done as usize,
        crate::belief::CompletedTrick {
            leader: 0,
            cards: [Card::from_id(0).unwrap(); 4],
            seats: [0; 4],
            winner: 0,
            points: 0,
        },
    );
    BeliefState {
        my_seat: mover,
        trump_card: root_belief.trump_card,
        trump_suit: st.trump_suit,
        trump_owner: root_belief.trump_owner,
        trump_played,
        to_move: mover,
        my_hand: st.hands[mover as usize],
        played_all,
        played_by: *played_by,
        void_mask: *void_mask,
        hand_sizes: [
            st.hands[0].len() as u8,
            st.hands[1].len() as u8,
            st.hands[2].len() as u8,
            st.hands[3].len() as u8,
        ],
        trick_cards: st.trick_cards,
        trick_seats: st.trick_seats,
        trick_len: st.trick_len,
        pts: st.pts,
        history: dummy_hist,
    }
}

fn masked_softmax40(logits: &[f32; 40], legal: CardSet) -> [f32; 40] {
    let mut max_l = f32::NEG_INFINITY;
    for c in legal.iter() {
        let l = logits[c.id() as usize];
        if l > max_l {
            max_l = l;
        }
    }
    let mut out = [0.0f32; 40];
    let mut sum = 0.0f32;
    for c in legal.iter() {
        let e = (logits[c.id() as usize] - max_l).exp();
        out[c.id() as usize] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for c in legal.iter() {
        out[c.id() as usize] *= inv;
    }
    out
}

fn scores_to_choice_and_policy(cands: &[Card], scores: &[f64]) -> (Card, [f32; 40]) {
    let mut best_idx = 0usize;
    let mut max_s = scores[0];
    for (i, &s) in scores.iter().enumerate().skip(1) {
        if s > max_s {
            max_s = s;
            best_idx = i;
        }
    }
    // Temperature-scaled softmax over utility scores (`scale = 45.0` utility units) for smooth distillation targets
    let mut pol = [0.0f32; 40];
    let mut sum = 0.0f64;
    for (i, &c) in cands.iter().enumerate() {
        let e = ((scores[i] - max_s) / 45.0).exp();
        pol[c.id() as usize] = e as f32;
        sum += e;
    }
    let inv = (1.0 / sum.max(1e-12)) as f32;
    for &c in cands {
        pol[c.id() as usize] *= inv;
    }
    (cands[best_idx], pol)
}

#[inline]
fn compute_move_prior(st: &DdsState, legal: CardSet, card: Card, tactical_pick: Card) -> f64 {
    let n = legal.len().max(1) as f64;
    if card == tactical_pick {
        return 0.52 + 0.48 / n;
    }
    let mut weight = 0.48 / n;
    if st.trick_len > 0 {
        let led_suit = st.trick_cards[0].suit();
        let mut win_card = st.trick_cards[0];
        let mut win_seat = st.trick_seats[0];
        for i in 1..(st.trick_len as usize) {
            let tc = st.trick_cards[i];
            if sueca_core::card_beats(tc, win_card, led_suit, st.trump_suit) {
                win_card = tc;
                win_seat = st.trick_seats[i];
            }
        }
        let partner_winning = team_of(win_seat) == team_of(st.to_move);
        if !partner_winning
            && card.points() >= 10
            && !sueca_core::card_beats(card, win_card, led_suit, st.trump_suit)
        {
            weight *= 0.25;
        } else if partner_winning
            && st.trick_len == 3
            && card.points() >= 10
            && (card.suit() != st.trump_suit || led_suit == st.trump_suit)
        {
            weight *= 1.8;
        }
    } else if card.suit() != st.trump_suit && card.points() == 10 {
        weight *= 0.45;
    }
    weight
}

#[inline]
fn make_dds_state(belief: &BeliefState, hands: [CardSet; 4]) -> DdsState {
    DdsState {
        hands,
        trump_suit: belief.trump_suit,
        to_move: belief.to_move,
        trick_cards: belief.trick_cards,
        trick_seats: belief.trick_seats,
        trick_len: belief.trick_len,
        pts: belief.pts,
    }
}

fn prune_publicly_equivalent_root_moves(belief: &BeliefState, legal: CardSet) -> CardSet {
    let mut dummy_hands = [CardSet::EMPTY; 4];
    dummy_hands[belief.my_seat as usize] = belief.my_hand;
    let other_seat = ((belief.my_seat + 1) % 4) as usize;
    let unseen = CardSet::FULL.bits() & !belief.played_all.bits() & !belief.my_hand.bits();
    let mut m = unseen;
    while m != 0 {
        let tz = m.trailing_zeros() as u8;
        m &= m - 1;
        dummy_hands[other_seat].insert(Card::from_id(tz).unwrap());
    }
    let st = DdsState {
        hands: dummy_hands,
        trump_suit: belief.trump_suit,
        to_move: belief.my_seat,
        trick_cards: [Card::from_id(0).unwrap(); 4],
        trick_seats: [0; 4],
        trick_len: 0,
        pts: belief.pts,
    };
    prune_equivalent_zero_point_cards(&st, legal)
}

#[cfg(test)]
mod human_tests {
    use super::*;
    use sueca_core::{Deal, GameState};

    #[test]
    fn adaptive_worlds_respect_public_information() {
        let mut rng = FastRng::new(73);
        let deal = Deal::random(&mut rng, 0);
        let mut state = GameState::from_deal(&deal);
        let mut belief = BeliefState::new(
            0,
            deal.trump_card,
            deal.trump_owner,
            deal.first_leader,
            deal.hands[0],
        );
        for _ in 0..12 {
            let seat = state.to_move;
            let card = state.legal_moves().lowest().unwrap();
            state.play(card).unwrap();
            belief.observe_play(seat, card);
        }
        let mut params = SearchParams::default();
        params.human_aware = true;
        let mut engine = DestrunfaiEngine::new(params, None, 14);
        for exact in [false, true] {
            let worlds = engine.draw_worlds(&belief, 20, None, exact);
            assert!(!worlds.is_empty() && worlds.len() <= 20);
            assert!((worlds.iter().map(|(_, w)| w).sum::<f64>() - 1.0).abs() < 1e-9);
            for (hands, weight) in worlds {
                assert!(weight >= 0.0 && weight.is_finite());
                assert_eq!(hands[0], belief.my_hand);
                let mut seen = belief.played_all.bits();
                for (seat, hand) in hands.iter().enumerate() {
                    assert_eq!(hand.len(), belief.hand_sizes[seat] as u32);
                    assert_eq!(seen & hand.bits(), 0);
                    seen |= hand.bits();
                }
                assert_eq!(seen, CardSet::FULL.bits());
                if !belief.trump_played {
                    assert!(hands[belief.trump_owner as usize].contains(belief.trump_card));
                }
            }
        }
    }
}
