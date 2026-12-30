//! Bitboard Double-Dummy Endgame Oracle (`DDS-Sueca`).
//!
//! Computes the exact minimax outcome under the true Portuguese Sueca match-point
//! utility `U(pts0)` (`1/2/4` match points + monotonic card-point tiebreaker), using:
//! 1. O(1) mathematical score-bound cutoffs (`min_pts0..=max_pts0`).
//! 2. Exact 0-point equivalent card compression (`2..=6` contiguous runs).
//! 3. Tactical move ordering (winners, trumps, point feeding, discards).
//! 4. Collision-safe Zobrist transposition table at trick boundaries.

use sueca_core::{card_beats, team_of, Card, CardSet, FastRng, Suit};

/// Strictly monotonic, strictly zero-sum Portuguese Sueca utility for Team 0 (`pts0` in `0..=120`).
///
/// Property: `utility_team0(p) == -utility_team0(120 - p)` and `utility_team0(p + 1) > utility_team0(p)`.
/// Range: `[-860, +860]`.
#[inline]
pub const fn utility_team0(pts0: u8) -> i16 {
    let mp_diff: i16 = match pts0 {
        120 => 4,
        91..=119 => 2,
        61..=90 => 1,
        60 => 0,
        30..=59 => -1,
        1..=29 => -2,
        0 => -4,
        _ => 4,
    };
    mp_diff * 200 + (pts0 as i16 - 60)
}

#[inline]
pub const fn utility_for_team(pts: [u8; 2], team: usize) -> i16 {
    utility_team0(pts[team])
}

pub const SCORE_MIN: i16 = -900;
pub const SCORE_MAX: i16 = 900;

#[derive(Copy, Clone, Debug)]
pub struct DdsState {
    pub hands: [CardSet; 4],
    pub trump_suit: Suit,
    pub to_move: u8,
    pub trick_cards: [Card; 4],
    pub trick_seats: [u8; 4],
    pub trick_len: u8,
    pub pts: [u8; 2],
}

impl DdsState {
    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.trick_len == 0
            && self.hands[0].is_empty()
            && self.hands[1].is_empty()
            && self.hands[2].is_empty()
            && self.hands[3].is_empty()
    }

    #[inline]
    pub fn tricks_remaining(&self) -> u32 {
        self.hands[self.to_move as usize].len()
    }

    #[inline]
    pub fn led_suit(&self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            Some(self.trick_cards[0].suit())
        }
    }

    #[inline]
    pub fn legal_moves(&self) -> CardSet {
        self.hands[self.to_move as usize].legal_moves(self.led_suit())
    }

    #[inline]
    pub fn apply(&self, card: Card) -> Self {
        let mut next = *self;
        let seat = next.to_move;
        next.hands[seat as usize].remove(card);
        let idx = next.trick_len as usize;
        next.trick_cards[idx] = card;
        next.trick_seats[idx] = seat;
        next.trick_len += 1;

        if next.trick_len < 4 {
            next.to_move = (seat + 1) % 4;
            return next;
        }

        let led_suit = next.trick_cards[0].suit();
        let mut best_idx = 0usize;
        let mut best_card = next.trick_cards[0];
        let mut trick_pts = best_card.points();

        for i in 1..4 {
            let c = next.trick_cards[i];
            trick_pts += c.points();
            if card_beats(c, best_card, led_suit, next.trump_suit) {
                best_card = c;
                best_idx = i;
            }
        }

        let winner = next.trick_seats[best_idx];
        next.pts[team_of(winner)] += trick_pts;
        next.trick_len = 0;
        next.to_move = winner;
        next
    }
}

/// Removes provably equivalent 0-point cards (`2, 3, 4, 5, 6`, rank `0..=4`) from `legal`.
///
/// Two 0-point cards `c1 < c2` of the same suit in `my_hand` are equivalent if
/// no card strictly between `c1` and `c2` is held by any OTHER player or on the current trick table.
#[inline]
pub fn prune_equivalent_zero_point_cards(state: &DdsState, legal: CardSet) -> CardSet {
    if legal.len() <= 1 {
        return legal;
    }
    let seat = state.to_move as usize;
    let mut other_active = 0u64;
    for s in 0..4 {
        if s != seat {
            other_active |= state.hands[s].bits();
        }
    }
    for i in 0..(state.trick_len as usize) {
        other_active |= state.trick_cards[i].bit();
    }

    let mut pruned = legal.bits();
    for suit_idx in 0..4u8 {
        let base = suit_idx * 10;
        // Ranks 0..=4 are the 0-point cards (2, 3, 4, 5, 6)
        let zero_mask = 0x1Fu64 << base;
        let my_zeros = pruned & zero_mask;
        if my_zeros.count_ones() <= 1 {
            continue;
        }
        let mut prev_rank: Option<u8> = None;
        for r in 0..=4u8 {
            let bit = 1u64 << (base + r);
            if (my_zeros & bit) != 0 {
                if let Some(pr) = prev_rank {
                    // Bits strictly between (base + pr) and (base + r)
                    let between_mask =
                        ((1u64 << (base + r)) - 1) & !((1u64 << (base + pr + 1)) - 1);
                    if (other_active & between_mask) == 0 {
                        // Keep the lower representative of an equivalent pair.
                        pruned &= !bit;
                        continue;
                    }
                }
                prev_rank = Some(r);
            }
        }
    }
    CardSet::from_raw_mask(pruned)
}

trait CardSetExt {
    fn from_raw_mask(mask: u64) -> CardSet;
}

impl CardSetExt for CardSet {
    #[inline]
    fn from_raw_mask(mask: u64) -> CardSet {
        let mut cs = CardSet::EMPTY;
        let mut m = mask;
        while m != 0 {
            let tz = m.trailing_zeros() as u8;
            m &= m - 1;
            cs.insert(Card::from_id(tz).unwrap());
        }
        cs
    }
}

#[derive(Copy, Clone, Default)]
struct TtEntry {
    key1: u64,
    key2: u64,
    gen: u32,
    lower: i16,
    upper: i16,
    best_card: u8,
}

pub struct DdsSolver {
    zobrist_card: [[u64; 40]; 4],
    zobrist_leader: [u64; 4],
    zobrist_trump: [u64; 4],
    zobrist_pts0: [u64; 121],
    tt: Vec<TtEntry>,
    tt_mask: usize,
    generation: u32,
    killers: [[u8; 2]; 41],
    pub nodes: u64,
}

impl DdsSolver {
    pub fn new(tt_bits: u32) -> Self {
        let mut rng = FastRng::new(0x5355_4543_415F_4444);
        let mut zobrist_card = [[0u64; 40]; 4];
        for s in 0..4 {
            for c in 0..40 {
                zobrist_card[s][c] = rng.next_u64();
            }
        }
        let mut zobrist_leader = [0u64; 4];
        for s in 0..4 {
            zobrist_leader[s] = rng.next_u64();
        }
        let mut zobrist_trump = [0u64; 4];
        for s in 0..4 {
            zobrist_trump[s] = rng.next_u64();
        }
        let mut zobrist_pts0 = [0u64; 121];
        for p in 0..=120 {
            zobrist_pts0[p] = rng.next_u64();
        }
        let size = 1usize << tt_bits.clamp(10, 22);
        Self {
            zobrist_card,
            zobrist_leader,
            zobrist_trump,
            zobrist_pts0,
            tt: vec![
                TtEntry {
                    key1: 0,
                    key2: 0,
                    gen: 0,
                    lower: SCORE_MIN,
                    upper: SCORE_MAX,
                    best_card: 255,
                };
                size
            ],
            tt_mask: size - 1,
            generation: 1,
            killers: [[255; 2]; 41],
            nodes: 0,
        }
    }

    /// Invalidate old transposition entries by advancing the generation.
    #[inline]
    pub fn clear_tt(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            for e in &mut self.tt {
                e.gen = 0;
            }
            self.generation = 1;
        }
    }

    #[inline]
    fn hash_trick_boundary(&self, state: &DdsState) -> (u64, u64) {
        let mut h = self.zobrist_leader[state.to_move as usize]
            ^ self.zobrist_trump[state.trump_suit as usize]
            ^ self.zobrist_pts0[state.pts[0] as usize];
        for s in 0..4 {
            let mut bits = state.hands[s].bits();
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                h ^= self.zobrist_card[s][c];
            }
        }
        // Second 64-bit verification key packing unique bitboard mix to prevent collisions
        let k2 = state.hands[0].bits().wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ state.hands[1].bits().rotate_left(17)
            ^ state.hands[2].bits().rotate_left(34)
            ^ state.hands[3].bits().rotate_left(51)
            ^ ((state.pts[0] as u64) << 56)
            ^ ((state.to_move as u64) << 52)
            ^ ((state.trump_suit as u64) << 49)
            ^ 1;
        (h, k2)
    }

    /// Returns exact Team 0 utility (`utility_team0(final_pts0)`) from `state`.
    pub fn solve_value(&mut self, state: &DdsState) -> i16 {
        self.alphabeta(state, SCORE_MIN, SCORE_MAX, true)
    }

    /// Fast PVS-pruned root best-move finder (2-3x faster than `solve_root_moves` when only the optimal move is needed).
    pub fn solve_best_move(&mut self, state: &DdsState) -> Card {
        let legal = prune_equivalent_zero_point_cards(state, state.legal_moves());
        if legal.len() <= 1 {
            return legal.lowest().unwrap();
        }
        let mut tt_best = 255u8;
        if state.trick_len == 0 {
            let keys = self.hash_trick_boundary(state);
            let entry = self.tt[(keys.0 as usize) & self.tt_mask];
            if entry.gen == self.generation && entry.key1 == keys.0 && entry.key2 == keys.1 {
                tt_best = entry.best_card;
            }
        }
        let ply_key = (state.hands[0].len()
            + state.hands[1].len()
            + state.hands[2].len()
            + state.hands[3].len()) as usize;
        let k_pair = self.killers[ply_key.min(40)];
        let mut ordered = [Card::from_id(0).unwrap(); 10];
        let count = order_moves_with_killers(state, legal, tt_best, k_pair, &mut ordered);

        let maximizing = team_of(state.to_move) == 0;
        let mut alpha = SCORE_MIN;
        let mut beta = SCORE_MAX;
        let mut best_card = ordered[0];
        let mut best_val = if maximizing { SCORE_MIN } else { SCORE_MAX };

        for (m_idx, &card) in ordered[..count].iter().enumerate() {
            let next = state.apply(card);
            let val = if m_idx == 0 {
                self.alphabeta(&next, alpha, beta, true)
            } else if maximizing {
                let mut v = self.alphabeta(&next, alpha, alpha + 1, true);
                if v > alpha && v < beta {
                    v = self.alphabeta(&next, alpha, beta, true);
                }
                v
            } else {
                let mut v = self.alphabeta(&next, beta - 1, beta, true);
                if v < beta && v > alpha {
                    v = self.alphabeta(&next, alpha, beta, true);
                }
                v
            };

            if maximizing {
                if val > best_val {
                    best_val = val;
                    best_card = card;
                }
                if best_val > alpha {
                    alpha = best_val;
                }
            } else {
                if val < best_val {
                    best_val = val;
                    best_card = card;
                }
                if best_val < beta {
                    beta = best_val;
                }
            }
        }
        best_card
    }

    /// Reference brute-force minimax without TT or equivalence pruning (used to verify the pruned solver).
    #[cfg(test)]
    pub fn solve_value_unpruned(&mut self, state: &DdsState) -> i16 {
        self.alphabeta(state, SCORE_MIN, SCORE_MAX, false)
    }

    fn alphabeta(&mut self, state: &DdsState, mut alpha: i16, mut beta: i16, use_opt: bool) -> i16 {
        self.nodes += 1;

        // 1. Mathematical score-bound cutoff (with locked mid-trick tightening)
        let mut min_pts0 = state.pts[0];
        let mut max_pts0 = 120 - state.pts[1];

        if use_opt && state.trick_len > 0 {
            let led_suit = state.trick_cards[0].suit();
            let mut win_card = state.trick_cards[0];
            let mut win_seat = state.trick_seats[0];
            let mut table_pts = win_card.points();
            for i in 1..(state.trick_len as usize) {
                let tc = state.trick_cards[i];
                table_pts += tc.points();
                if card_beats(tc, win_card, led_suit, state.trump_suit) {
                    win_card = tc;
                    win_seat = state.trick_seats[i];
                }
            }
            if table_pts > 0 {
                let mut can_overtake = false;
                let rem_in_trick = 4 - state.trick_len;
                for offset in 0..rem_in_trick {
                    let s = ((state.to_move + offset) % 4) as usize;
                    if team_of(s as u8) == team_of(win_seat) {
                        continue;
                    }
                    let opp_legal = state.hands[s].legal_moves(Some(led_suit));
                    if opp_legal
                        .iter()
                        .any(|c| card_beats(c, win_card, led_suit, state.trump_suit))
                    {
                        can_overtake = true;
                        break;
                    }
                }
                if !can_overtake {
                    if team_of(win_seat) == 0 {
                        min_pts0 = min_pts0.saturating_add(table_pts);
                    } else {
                        max_pts0 = max_pts0.saturating_sub(table_pts);
                    }
                }
            }
        }

        if min_pts0 >= max_pts0 {
            return utility_team0(min_pts0);
        }
        if use_opt {
            let lb = utility_team0(min_pts0);
            let ub = utility_team0(max_pts0);
            if lb == ub {
                return lb;
            }
            if lb >= beta {
                return lb;
            }
            if ub <= alpha {
                return ub;
            }
            if lb > alpha {
                alpha = lb;
            }
            if ub < beta {
                beta = ub;
            }
        }

        // 2. Transposition Table lookup at trick boundary
        let at_boundary = use_opt && state.trick_len == 0;
        let mut tt_best: u8 = 255;
        let mut keys = (0u64, 0u64);
        if at_boundary {
            keys = self.hash_trick_boundary(state);
            let idx = (keys.0 as usize) & self.tt_mask;
            let entry = self.tt[idx];
            if entry.gen == self.generation && entry.key1 == keys.0 && entry.key2 == keys.1 {
                if entry.lower >= beta {
                    return entry.lower;
                }
                if entry.upper <= alpha {
                    return entry.upper;
                }
                if entry.lower == entry.upper {
                    return entry.lower;
                }
                alpha = alpha.max(entry.lower);
                beta = beta.min(entry.upper);
                tt_best = entry.best_card;
            }
        }

        let raw_legal = state.legal_moves();
        let legal = if use_opt {
            prune_equivalent_zero_point_cards(state, raw_legal)
        } else {
            raw_legal
        };

        let ply_key = (state.hands[0].len()
            + state.hands[1].len()
            + state.hands[2].len()
            + state.hands[3].len()) as usize;
        let k_pair = self.killers[ply_key.min(40)];

        let mut moves = [Card::from_id(0).unwrap(); 10];
        let n_moves = if use_opt {
            order_moves_with_killers(state, legal, tt_best, k_pair, &mut moves)
        } else {
            let mut k = 0;
            for c in legal.iter() {
                moves[k] = c;
                k += 1;
            }
            k
        };

        let orig_alpha = alpha;
        let orig_beta = beta;
        let maximizing = team_of(state.to_move) == 0;
        let mut best_card = moves[0].id();
        let mut best_val = if maximizing { SCORE_MIN } else { SCORE_MAX };

        for (m_idx, &card) in moves[..n_moves].iter().enumerate() {
            let next = state.apply(card);
            let val = if !use_opt || m_idx == 0 {
                self.alphabeta(&next, alpha, beta, use_opt)
            } else if maximizing {
                // Principal Variation Search (Null-Window [alpha, alpha + 1])
                let mut v = self.alphabeta(&next, alpha, alpha + 1, true);
                if v > alpha && v < beta {
                    v = self.alphabeta(&next, alpha, beta, true);
                }
                v
            } else {
                // Principal Variation Search (Null-Window [beta - 1, beta])
                let mut v = self.alphabeta(&next, beta - 1, beta, true);
                if v < beta && v > alpha {
                    v = self.alphabeta(&next, alpha, beta, true);
                }
                v
            };

            if maximizing {
                if val > best_val {
                    best_val = val;
                    best_card = card.id();
                }
                if best_val > alpha {
                    alpha = best_val;
                }
                if alpha >= beta {
                    let cid = card.id();
                    if self.killers[ply_key.min(40)][0] != cid {
                        self.killers[ply_key.min(40)][1] = self.killers[ply_key.min(40)][0];
                        self.killers[ply_key.min(40)][0] = cid;
                    }
                    break;
                }
            } else {
                if val < best_val {
                    best_val = val;
                    best_card = card.id();
                }
                if best_val < beta {
                    beta = best_val;
                }
                if alpha >= beta {
                    let cid = card.id();
                    if self.killers[ply_key.min(40)][0] != cid {
                        self.killers[ply_key.min(40)][1] = self.killers[ply_key.min(40)][0];
                        self.killers[ply_key.min(40)][0] = cid;
                    }
                    break;
                }
            }
        }

        if at_boundary {
            let idx = (keys.0 as usize) & self.tt_mask;
            let mut lower = SCORE_MIN;
            let mut upper = SCORE_MAX;
            if best_val <= orig_alpha {
                upper = best_val;
            } else if best_val >= orig_beta {
                lower = best_val;
            } else {
                lower = best_val;
                upper = best_val;
            }
            let gen = self.generation;
            let cur = &mut self.tt[idx];
            if cur.gen == gen && cur.key1 == keys.0 && cur.key2 == keys.1 {
                cur.lower = cur.lower.max(lower);
                cur.upper = cur.upper.min(upper);
                cur.best_card = best_card;
            } else {
                *cur = TtEntry {
                    key1: keys.0,
                    key2: keys.1,
                    gen,
                    lower,
                    upper,
                    best_card,
                };
            }
        }

        best_val
    }
}

/// Fast stack-only tactical move ordering with TT move + Killer moves for PVS cutoffs.
#[inline]
fn order_moves_with_killers(
    state: &DdsState,
    legal: CardSet,
    tt_best: u8,
    killers: [u8; 2],
    out: &mut [Card; 10],
) -> usize {
    let mut scored = [(0i16, Card::from_id(0).unwrap()); 10];
    let mut n = 0usize;
    let trump = state.trump_suit;

    if state.trick_len == 0 {
        for c in legal.iter() {
            let mut prio = 0i16;
            if c.id() == tt_best {
                prio += 10_000;
            } else if c.id() == killers[0] {
                prio += 450;
            } else if c.id() == killers[1] {
                prio += 300;
            }
            // Prefer leading high non-trumps (Aces/7s) or low cards
            if c.suit() != trump {
                prio += (c.rank() as i16) * 10 + (c.points() as i16) * 4;
            } else {
                prio += c.rank() as i16;
            }
            scored[n] = (prio, c);
            n += 1;
        }
    } else {
        let led_suit = state.trick_cards[0].suit();
        let mut win_card = state.trick_cards[0];
        let mut win_seat = state.trick_seats[0];
        let mut table_pts = win_card.points() as i16;
        for i in 1..(state.trick_len as usize) {
            let tc = state.trick_cards[i];
            table_pts += tc.points() as i16;
            if card_beats(tc, win_card, led_suit, trump) {
                win_card = tc;
                win_seat = state.trick_seats[i];
            }
        }
        let partner_winning = team_of(win_seat) == team_of(state.to_move);
        let is_last = state.trick_len == 3;

        for c in legal.iter() {
            let mut prio = 0i16;
            if c.id() == tt_best {
                prio += 10_000;
            } else if c.id() == killers[0] {
                prio += 450;
            } else if c.id() == killers[1] {
                prio += 300;
            }
            if partner_winning {
                if is_last && (c.suit() != trump || led_suit == trump) {
                    // Feed maximum points on guaranteed partner trick
                    prio += (c.points() as i16) * 20;
                } else {
                    // Duck cheaply without wasting points/trumps
                    prio -= (c.points() as i16) * 10 + ((c.suit() == trump) as i16) * 30;
                }
            } else if card_beats(c, win_card, led_suit, trump) {
                // Winning opponent trick: prioritize when points are on the table, using cheapest winner
                prio += 200 + table_pts * 8 - (c.rank() as i16) * 3;
            } else {
                // Losing: discard lowest non-trump 0-point card
                prio -= (c.points() as i16) * 15
                    + ((c.suit() == trump) as i16) * 40
                    + (c.rank() as i16);
            }
            scored[n] = (prio, c);
            n += 1;
        }
    }

    // Insertion sort descending (at most ten moves)
    for i in 1..n {
        let key = scored[i];
        let mut j = i;
        while j > 0 && scored[j - 1].0 < key.0 {
            scored[j] = scored[j - 1];
            j -= 1;
        }
        scored[j] = key;
    }

    for i in 0..n {
        out[i] = scored[i].1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use sueca_core::{Deal, GameState};

    #[test]
    fn utility_is_strictly_monotonic_and_zero_sum() {
        for p in 0..=120u8 {
            assert_eq!(utility_team0(p), -utility_team0(120 - p));
            if p < 120 {
                assert!(utility_team0(p + 1) > utility_team0(p));
            }
        }
    }

    #[test]
    fn pruned_dds_matches_unpruned_minimax_exactly() {
        let mut rng = FastRng::new(999);
        let mut solver_opt = DdsSolver::new(16);
        let mut solver_ref = DdsSolver::new(10);

        // Play random deals down to 3 tricks remaining (12 plies) and compare the exact scores.
        for case_idx in 0..120 {
            let deal = Deal::random(&mut rng, (case_idx % 4) as u8);
            let mut gs = GameState::from_deal(&deal);
            // Advance 7 tricks (28 plies) + 0..3 extra plies (mid-trick states too)
            let pre_plies = 28 + (case_idx % 4);
            for _ in 0..pre_plies {
                let legal = gs.legal_moves();
                let pick = legal
                    .iter()
                    .nth(rng.gen_range(legal.len() as usize))
                    .unwrap();
                gs.play(pick).unwrap();
            }

            let mut trick_cards = [Card::from_id(0).unwrap(); 4];
            for i in 0..(gs.trick_len as usize) {
                trick_cards[i] = gs.trick_cards[i].unwrap();
            }
            let dds_state = DdsState {
                hands: gs.hands,
                trump_suit: gs.trump_suit,
                to_move: gs.to_move,
                trick_cards,
                trick_seats: gs.trick_seats,
                trick_len: gs.trick_len,
                pts: gs.points,
            };

            // Intentionally do NOT call `solver_opt.clear_tt()` across all 120 random deals
            // to verify 128-bit persistent cross-world Transposition Table exactness.
            let v_opt = solver_opt.solve_value(&dds_state);
            let v_ref = solver_ref.solve_value_unpruned(&dds_state);
            assert_eq!(
                v_opt, v_ref,
                "DDS mismatch at case {}: opt={} vs ref={}",
                case_idx, v_opt, v_ref
            );
            let best_mv = solver_opt.solve_best_move(&dds_state);
            let v_after = solver_opt.solve_value(&dds_state.apply(best_mv));
            assert_eq!(
                v_after, v_ref,
                "solve_best_move suboptimal at case {}: after={} vs ref={}",
                case_idx, v_after, v_ref
            );
        }
    }
}
