//! Imperfect-information belief tracking, constrained bitboard determinization,
//! and importance sampling guided by tactical and neural belief models.

use std::collections::HashMap;

use sueca_core::{card_beats, team_of, Card, CardSet, FastRng, Rank, Suit};

#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub struct CompletedTrick {
    pub leader: u8,
    pub cards: [Card; 4],
    pub seats: [u8; 4],
    pub winner: u8,
    pub points: u8,
}

#[derive(Clone, Debug)]
pub struct BeliefState {
    pub my_seat: u8,
    pub trump_card: Card,
    pub trump_suit: Suit,
    pub trump_owner: u8,
    pub trump_played: bool,
    pub to_move: u8,
    pub my_hand: CardSet,
    pub played_all: CardSet,
    pub played_by: [CardSet; 4],
    /// Bit `suit as u8` is 1 if `seat` is known to be void in `suit`.
    pub void_mask: [u8; 4],
    pub hand_sizes: [u8; 4],
    pub trick_cards: [Card; 4],
    pub trick_seats: [u8; 4],
    pub trick_len: u8,
    pub pts: [u8; 2],
    pub history: Vec<CompletedTrick>,
}

impl BeliefState {
    pub fn new(
        my_seat: u8,
        trump_card: Card,
        trump_owner: u8,
        leader: u8,
        my_hand: CardSet,
    ) -> Self {
        Self {
            my_seat,
            trump_card,
            trump_suit: trump_card.suit(),
            trump_owner,
            trump_played: false,
            to_move: leader,
            my_hand,
            played_all: CardSet::EMPTY,
            played_by: [CardSet::EMPTY; 4],
            void_mask: [0; 4],
            hand_sizes: [10, 10, 10, 10],
            trick_cards: [Card::from_id(0).unwrap(); 4],
            trick_seats: [0; 4],
            trick_len: 0,
            pts: [0, 0],
            history: Vec::with_capacity(10),
        }
    }

    pub fn observe_play(&mut self, seat: u8, card: Card) {
        if seat == self.my_seat {
            self.my_hand.remove(card);
        }
        if card == self.trump_card {
            self.trump_played = true;
        }
        self.played_all.insert(card);
        self.played_by[seat as usize].insert(card);
        self.hand_sizes[seat as usize] = self.hand_sizes[seat as usize].saturating_sub(1);

        if self.trick_len > 0 {
            let led_suit = self.trick_cards[0].suit();
            if card.suit() != led_suit {
                self.void_mask[seat as usize] |= 1u8 << (led_suit as u8);
            }
        }

        let idx = self.trick_len as usize;
        self.trick_cards[idx] = card;
        self.trick_seats[idx] = seat;
        self.trick_len += 1;

        if self.trick_len < 4 {
            self.to_move = (seat + 1) % 4;
            return;
        }

        let led_suit = self.trick_cards[0].suit();
        let mut best_idx = 0usize;
        let mut best_card = self.trick_cards[0];
        let mut trick_pts = best_card.points();

        for i in 1..4 {
            let c = self.trick_cards[i];
            trick_pts += c.points();
            if card_beats(c, best_card, led_suit, self.trump_suit) {
                best_card = c;
                best_idx = i;
            }
        }

        let winner = self.trick_seats[best_idx];
        self.pts[team_of(winner)] += trick_pts;
        self.history.push(CompletedTrick {
            leader: self.trick_seats[0],
            cards: self.trick_cards,
            seats: self.trick_seats,
            winner,
            points: trick_pts,
        });
        self.trick_len = 0;
        self.to_move = winner;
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
        self.my_hand.legal_moves(self.led_suit())
    }

    /// Samples one constraint-valid hidden hand assignment `[CardSet; 4]` using
    /// Most-Constrained-Card-First assignment with fast backtracking fallback.
    pub fn sample_consistent_hands(&self, rng: &mut FastRng) -> [CardSet; 4] {
        let mut hands = [CardSet::EMPTY; 4];
        hands[self.my_seat as usize] = self.my_hand;

        let mut needed = self.hand_sizes;
        needed[self.my_seat as usize] = 0;

        let mut unseen_bits = CardSet::FULL.bits() & !self.played_all.bits() & !self.my_hand.bits();

        if !self.trump_played && self.trump_owner != self.my_seat {
            let to = self.trump_owner as usize;
            if needed[to] > 0 && (unseen_bits & self.trump_card.bit()) != 0 {
                hands[to].insert(self.trump_card);
                unseen_bits &= !self.trump_card.bit();
                needed[to] -= 1;
            }
        }

        let mut pool = [Card::from_id(0).unwrap(); 30];
        let mut n_pool = 0usize;
        let mut m = unseen_bits;
        while m != 0 {
            let tz = m.trailing_zeros() as u8;
            m &= m - 1;
            pool[n_pool] = Card::from_id(tz).unwrap();
            n_pool += 1;
        }

        if n_pool == 0 {
            return hands;
        }

        let others = [
            ((self.my_seat + 1) % 4) as usize,
            ((self.my_seat + 2) % 4) as usize,
            ((self.my_seat + 3) % 4) as usize,
        ];

        // Try up to 16 randomized most-constrained-card passes
        for _attempt in 0..16 {
            // Fisher-Yates shuffle pool
            for i in (1..n_pool).rev() {
                let j = rng.gen_range(i + 1);
                pool.swap(i, j);
            }
            // Sort cards stably by ascending number of allowed seats (most constrained cards first)
            pool[..n_pool].sort_by_key(|c| {
                let s_bit = 1u8 << (c.suit() as u8);
                let mut deg = 0u8;
                for &p in &others {
                    if needed[p] > 0 && (self.void_mask[p] & s_bit) == 0 {
                        deg += 1;
                    }
                }
                deg
            });

            let mut cur_hands = hands;
            let mut cur_needed = needed;
            let mut ok = true;

            for &card in &pool[..n_pool] {
                let s_bit = 1u8 << (card.suit() as u8);
                let mut cands = [0usize; 3];
                let mut weights = [0usize; 3];
                let mut nc = 0usize;
                let mut w_sum = 0usize;

                for &p in &others {
                    if cur_needed[p] > 0 && (self.void_mask[p] & s_bit) == 0 {
                        cands[nc] = p;
                        // Weight proportional to remaining open slots for uniform distribution.
                        let w = cur_needed[p] as usize;
                        weights[nc] = w;
                        w_sum += w;
                        nc += 1;
                    }
                }

                if nc == 0 {
                    ok = false;
                    break;
                }

                let pick_p = if nc == 1 {
                    cands[0]
                } else {
                    let mut r = rng.gen_range(w_sum);
                    let mut chosen = cands[nc - 1];
                    for k in 0..nc {
                        if r < weights[k] {
                            chosen = cands[k];
                            break;
                        }
                        r -= weights[k];
                    }
                    chosen
                };

                cur_hands[pick_p].insert(card);
                cur_needed[pick_p] -= 1;
            }

            if ok {
                return cur_hands;
            }
        }

        // Exact backtracking solver if greedy attempts hit a tight constraint corner case
        let mut bt_hands = hands;
        let mut bt_needed = needed;
        if backtrack_assign(
            &pool[..n_pool],
            0,
            &others,
            &self.void_mask,
            &mut bt_needed,
            &mut bt_hands,
        ) {
            return bt_hands;
        }

        // Ultimate fallback ignoring void constraints (should never occur in legal play)
        let mut fb_hands = hands;
        let mut fb_needed = needed;
        for &card in &pool[..n_pool] {
            for &p in &others {
                if fb_needed[p] > 0 {
                    fb_hands[p].insert(card);
                    fb_needed[p] -= 1;
                    break;
                }
            }
        }
        fb_hands
    }

    /// Computes Bayesian log-likelihood `log P(observed_history | candidate_remaining_hands)`
    /// by replaying past tricks against a calibrated tactical Sueca policy model.
    pub fn bayesian_log_likelihood(&self, rem_hands: &[CardSet; 4], adaptive: bool) -> f64 {
        if self.history.is_empty() && self.trick_len == 0 {
            return 0.0;
        }

        // Reconstruct each seat's full initial 10-card hand in this candidate world
        let mut sim_hands = [CardSet::EMPTY; 4];
        for s in 0..4 {
            sim_hands[s] = card_set_union(rem_hands[s], self.played_by[s]);
        }

        let mut log_l = 0.0f64;
        let mut seat_log_l = [0.0f64; 4];
        let mut penalize = |seat: u8, amount: f64| {
            log_l -= amount;
            if adaptive {
                seat_log_l[seat as usize] -= amount;
            }
        };
        let trump = self.trump_suit;

        for tr in &self.history {
            let led_suit = tr.cards[0].suit();
            let mut win_card = tr.cards[0];
            let mut win_seat = tr.seats[0];
            let mut pts_so_far = win_card.points();

            // Seat 0 of trick led `tr.cards[0]`
            sim_hands[tr.seats[0] as usize].remove(tr.cards[0]);

            for pos in 1..4 {
                let seat = tr.seats[pos];
                let played_card = tr.cards[pos];
                let hand = sim_hands[seat as usize];

                if seat != self.my_seat {
                    let legal = hand.legal_moves(Some(led_suit));
                    if legal.len() > 1 {
                        let partner_winning = team_of(win_seat) == team_of(seat);

                        // Signal A: Throwing a high point card (7 or A) into an opponent's winning card
                        // when holding a strictly cheaper legal alternative.
                        if !partner_winning
                            && played_card.points() >= 10
                            && !card_beats(played_card, win_card, led_suit, trump)
                        {
                            let had_cheaper =
                                legal.iter().any(|c| c.points() < played_card.points());
                            if had_cheaper {
                                penalize(seat, 2.8);
                            }
                        }

                        // Signal B: In 4th seat, partner is guaranteed to win the trick,
                        // yet player failed to feed an available non-trump 7 or Ace.
                        if pos == 3 && partner_winning && played_card.points() == 0 {
                            let had_fat_feed = legal.iter().any(|c| {
                                c.points() >= 10 && (c.suit() != trump || led_suit == trump)
                            });
                            if had_fat_feed {
                                penalize(seat, 1.8);
                            }
                        }

                        // Signal C: In 4th seat, opponent is winning a valuable trick (>= 10 pts),
                        // yet player failed to win/cut despite holding a winning card.
                        if pos == 3
                            && !partner_winning
                            && pts_so_far >= 10
                            && !card_beats(played_card, win_card, led_suit, trump)
                        {
                            let could_win = legal
                                .iter()
                                .any(|c| card_beats(c, win_card, led_suit, trump));
                            if could_win {
                                penalize(seat, 1.6);
                            }
                        }

                        // Signal D: Dumping a high point card (7 or A) on an opponent's trick when void
                        if hand.of_suit(led_suit).is_empty()
                            && !partner_winning
                            && played_card.suit() != trump
                            && played_card.points() >= 10
                        {
                            let had_low_discard =
                                legal.iter().any(|c| c.suit() != trump && c.points() == 0);
                            if had_low_discard {
                                penalize(seat, 3.0);
                            }
                        }
                    }
                }

                sim_hands[seat as usize].remove(played_card);
                pts_so_far += played_card.points();
                if card_beats(played_card, win_card, led_suit, trump) {
                    win_card = played_card;
                    win_seat = seat;
                }
            }
        }

        // Also check partial current trick plays.
        if self.trick_len > 0 {
            let led_suit = self.trick_cards[0].suit();
            let mut win_card = self.trick_cards[0];
            let mut win_seat = self.trick_seats[0];
            sim_hands[win_seat as usize].remove(win_card);

            for pos in 1..(self.trick_len as usize) {
                let seat = self.trick_seats[pos];
                let played_card = self.trick_cards[pos];
                let hand = sim_hands[seat as usize];
                if seat != self.my_seat {
                    let legal = hand.legal_moves(Some(led_suit));
                    if legal.len() > 1 {
                        let partner_winning = team_of(win_seat) == team_of(seat);
                        if !partner_winning
                            && played_card.points() >= 10
                            && !card_beats(played_card, win_card, led_suit, trump)
                            && legal.iter().any(|c| c.points() < played_card.points())
                        {
                            penalize(seat, 2.8);
                        }
                        if pos == 3
                            && partner_winning
                            && played_card.points() == 0
                            && legal.iter().any(|c| {
                                c.points() >= 10 && (c.suit() != trump || led_suit == trump)
                            })
                        {
                            penalize(seat, 1.8);
                        }
                    }
                }
                sim_hands[seat as usize].remove(played_card);
                if card_beats(played_card, win_card, led_suit, trump) {
                    win_card = played_card;
                    win_seat = seat;
                }
            }
        }

        if adaptive {
            // Marginalize an uncertain tactical/unconstrained style independently per seat.
            seat_log_l
                .iter()
                .map(|&ll| (0.85 * ll.exp() + 0.15).ln())
                .sum()
        } else {
            log_l
        }
    }

    /// Samples strictly `k` consistent worlds (no 4x oversampling) and assigns normalized
    /// Neuro-Bayesian posterior weights â€” used when `--worlds W` enforces an exact common world cap.
    pub fn sample_exact_k_posterior_worlds(
        &self,
        k: usize,
        belief_logits: Option<&[[f32; 40]; 3]>,
        rng: &mut FastRng,
        adaptive: bool,
    ) -> Vec<([CardSet; 4], f64)> {
        if k == 0 {
            return Vec::new();
        }
        let others = [
            ((self.my_seat + 1) % 4) as usize,
            ((self.my_seat + 2) % 4) as usize,
            ((self.my_seat + 3) % 4) as usize,
        ];
        let nn_log_p: Option<[[f64; 40]; 3]> = belief_logits.map(|bl| {
            let mut table = [[0.0f64; 40]; 3];
            for cid in 0..40 {
                let p0 = 1.0 / (1.0 + (-(bl[0][cid] as f64)).exp());
                let p1 = 1.0 / (1.0 + (-(bl[1][cid] as f64)).exp());
                let p2 = 1.0 / (1.0 + (-(bl[2][cid] as f64)).exp());
                let denom = p0 + p1 + p2 + 0.15;
                table[0][cid] = ((p0 + 0.05) / denom).ln();
                table[1][cid] = ((p1 + 0.05) / denom).ln();
                table[2][cid] = ((p2 + 0.05) / denom).ln();
            }
            table
        });

        let mut raw = Vec::with_capacity(k);
        let mut max_ll = f64::NEG_INFINITY;
        for _ in 0..k {
            let h = self.sample_consistent_hands(rng);
            let mut ll = self.bayesian_log_likelihood(&h, adaptive);
            if let Some(ref tbl) = nn_log_p {
                for (rel_idx, &seat) in others.iter().enumerate() {
                    let mut m = h[seat].bits();
                    while m != 0 {
                        let cid = m.trailing_zeros() as usize;
                        m &= m - 1;
                        ll += 0.15 * tbl[rel_idx][cid];
                    }
                }
            }
            if ll > max_ll {
                max_ll = ll;
            }
            raw.push((h, ll));
        }

        let mut sum_w = 0.0f64;
        for item in &mut raw {
            let w = (item.1 - max_ll).exp();
            item.1 = w;
            sum_w += w;
        }
        let inv = if sum_w > 0.0 {
            1.0 / sum_w
        } else {
            1.0 / (k as f64)
        };
        for item in &mut raw {
            item.1 *= inv;
        }
        raw
    }

    /// Neuro-Bayesian Oversampled Importance Filtering + Exact Belief Deduplication (`DestrunfAI`).
    ///
    /// Draws an oversampled pool of constraint-valid worlds,
    /// scores each world with the joint tactical Bayesian log-likelihood + calibrated `BeliefNet`
    /// card-ownership log-probabilities, deduplicates identical `[CardSet; 4]` worlds (giving exact
    /// belief-space enumeration in late tricks), and retains the top `k` highest-posterior worlds.
    pub fn sample_mcmc_worlds(
        &self,
        k: usize,
        belief_logits: Option<&[[f32; 40]; 3]>,
        rng: &mut FastRng,
        adaptive: bool,
    ) -> Vec<([CardSet; 4], f64)> {
        if k == 0 {
            return Vec::new();
        }
        let others = [
            ((self.my_seat + 1) % 4) as usize,
            ((self.my_seat + 2) % 4) as usize,
            ((self.my_seat + 3) % 4) as usize,
        ];

        // Precompute calibrated per-card categorical log-probabilities `ln P(owner(c) = r)` from BCE logits
        let nn_log_p: Option<[[f64; 40]; 3]> = belief_logits.map(|bl| {
            let mut table = [[0.0f64; 40]; 3];
            for cid in 0..40 {
                let p0 = 1.0 / (1.0 + (-(bl[0][cid] as f64)).exp());
                let p1 = 1.0 / (1.0 + (-(bl[1][cid] as f64)).exp());
                let p2 = 1.0 / (1.0 + (-(bl[2][cid] as f64)).exp());
                let denom = p0 + p1 + p2 + 0.15;
                table[0][cid] = ((p0 + 0.05) / denom).ln();
                table[1][cid] = ((p1 + 0.05) / denom).ln();
                table[2][cid] = ((p2 + 0.05) / denom).ln();
            }
            table
        });

        let has_history = !self.history.is_empty() || self.trick_len > 0;
        let oversample = if has_history || nn_log_p.is_some() {
            (k * 4).max(160)
        } else {
            k
        };

        // First collect raw `(hands, key, ll)` across `oversample` independent draws
        let mut draws: Vec<([CardSet; 4], [u64; 3], f64)> = Vec::with_capacity(oversample);
        let mut max_ll = f64::NEG_INFINITY;

        for _ in 0..oversample {
            let h = self.sample_consistent_hands(rng);
            let mut ll = self.bayesian_log_likelihood(&h, adaptive);
            if let Some(ref tbl) = nn_log_p {
                for (rel_idx, &seat) in others.iter().enumerate() {
                    let mut m = h[seat].bits();
                    while m != 0 {
                        let cid = m.trailing_zeros() as usize;
                        m &= m - 1;
                        ll += 0.15 * tbl[rel_idx][cid];
                    }
                }
            }
            if ll > max_ll {
                max_ll = ll;
            }
            let key = [
                h[others[0]].bits(),
                h[others[1]].bits(),
                h[others[2]].bits(),
            ];
            draws.push((h, key, ll));
        }

        // Exact deduplication: accumulate importance mass `sum exp(ll - max_ll)` for identical worlds
        // so late-game DDS never solves the same hidden-hand world twice.
        let mut unique_map: HashMap<[u64; 3], usize> = HashMap::with_capacity(draws.len());
        let mut unique: Vec<([CardSet; 4], f64, f64)> = Vec::with_capacity(draws.len());

        for (h, key, ll) in draws {
            let w = (ll - max_ll).exp();
            if let Some(&idx) = unique_map.get(&key) {
                unique[idx].1 += w;
            } else {
                let jitter = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 1e-9;
                unique_map.insert(key, unique.len());
                unique.push((h, w, jitter));
            }
        }

        if unique.len() > k {
            unique.sort_by(|a, b| {
                (b.1 + b.2)
                    .partial_cmp(&(a.1 + a.2))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            unique.truncate(k);
        }

        let sum_w: f64 = unique.iter().map(|x| x.1).sum();
        let inv = if sum_w > 0.0 {
            1.0 / sum_w
        } else {
            1.0 / (unique.len().max(1) as f64)
        };

        let mut result: Vec<([CardSet; 4], f64)> =
            unique.into_iter().map(|(h, w, _)| (h, w * inv)).collect();

        // Shuffle selected posterior worlds so any anytime deadline cutoff evaluates an unbiased prefix.
        for i in (1..result.len()).rev() {
            let j = rng.gen_range(i + 1);
            result.swap(i, j);
        }
        result
    }
}

#[inline]
fn card_set_union(a: CardSet, b: CardSet) -> CardSet {
    let mut out = a;
    for c in b.iter() {
        out.insert(c);
    }
    out
}

fn backtrack_assign(
    pool: &[Card],
    idx: usize,
    others: &[usize; 3],
    void_mask: &[u8; 4],
    needed: &mut [u8; 4],
    hands: &mut [CardSet; 4],
) -> bool {
    if idx == pool.len() {
        return true;
    }
    let card = pool[idx];
    let s_bit = 1u8 << (card.suit() as u8);
    for &p in others {
        if needed[p] > 0 && (void_mask[p] & s_bit) == 0 {
            needed[p] -= 1;
            hands[p].insert(card);
            if backtrack_assign(pool, idx + 1, others, void_mask, needed, hands) {
                return true;
            }
            hands[p].remove(card);
            needed[p] += 1;
        }
    }
    false
}

/// Strong, zero-alloc tactical Sueca policy used both for tree priors and fast rollouts.
pub fn tactical_policy_move(
    hands: &[CardSet; 4],
    seat: u8,
    trump_suit: Suit,
    played_all: CardSet,
    trick_cards: &[Card; 4],
    trick_seats: &[u8; 4],
    trick_len: u8,
) -> Card {
    let my_hand = hands[seat as usize];
    let led_suit = if trick_len == 0 {
        None
    } else {
        Some(trick_cards[0].suit())
    };
    let legal = my_hand.legal_moves(led_suit);
    if legal.len() == 1 {
        return legal.lowest().unwrap();
    }

    let is_boss = |c: Card| -> bool {
        let suit_all = CardSet::FULL.of_suit(c.suit());
        for higher in suit_all.iter() {
            if higher.rank() > c.rank() && !played_all.contains(higher) && !my_hand.contains(higher)
            {
                return false;
            }
        }
        true
    };

    // Leading the trick
    if trick_len == 0 {
        // 1. Cash boss non-trump cards (Aces, or 7 when Ace already played)
        let mut best_boss: Option<Card> = None;
        for c in legal.iter() {
            if c.suit() != trump_suit && is_boss(c) {
                if best_boss.map_or(true, |b| c.points() > b.points()) {
                    best_boss = Some(c);
                }
            }
        }
        if let Some(c) = best_boss {
            return c;
        }

        // 2. If holding >= 4 trumps including boss trump, pull trumps.
        let my_trumps = my_hand.of_suit(trump_suit);
        if my_trumps.len() >= 4 {
            if let Some(top_t) = my_trumps.highest() {
                if is_boss(top_t) {
                    return top_t;
                }
            }
        }

        // 3. Lead lowest 0-point non-trump (prefer short suit to set up cuts, avoid bare 7)
        let mut best_lead: Option<(i32, Card)> = None;
        for c in legal.iter() {
            let is_t = c.suit() == trump_suit;
            let suit_len = my_hand.of_suit(c.suit()).len() as i32;
            // Penalty for leading a risky 7 or trump
            let mut cost = (is_t as i32) * 100 + (c.points() as i32) * 12 + (c.rank() as i32);
            if !is_t && c.points() == 0 && suit_len <= 2 {
                cost -= 8; // Short-suit safe lead
            }
            if best_lead.map_or(true, |(bc, _)| cost < bc) {
                best_lead = Some((cost, c));
            }
        }
        return best_lead.unwrap().1;
    }

    // Following in trick
    let ls = led_suit.unwrap();
    let mut win_card = trick_cards[0];
    let mut win_seat = trick_seats[0];
    let mut table_pts = win_card.points();
    for i in 1..(trick_len as usize) {
        let tc = trick_cards[i];
        table_pts += tc.points();
        if card_beats(tc, win_card, ls, trump_suit) {
            win_card = tc;
            win_seat = trick_seats[i];
        }
    }

    let partner_winning = team_of(win_seat) == team_of(seat);
    let is_last = trick_len == 3;
    let can_follow = !my_hand.of_suit(ls).is_empty();

    if partner_winning {
        let partner_locked = is_last
            || (win_card.suit() == trump_suit && win_card.rank() >= Rank::King)
            || is_boss(win_card);
        if partner_locked {
            // Feed highest non-trump point card.
            let mut best_feed: Option<Card> = None;
            for c in legal.iter() {
                if c.suit() == trump_suit && ls != trump_suit {
                    continue;
                }
                if c.points() > 0 && best_feed.map_or(true, |b| c.points() > b.points()) {
                    best_feed = Some(c);
                }
            }
            if let Some(c) = best_feed {
                return c;
            }
        }
        return lowest_cost_discard(legal, trump_suit);
    }

    // Opponent currently winning
    let mut winners = [Card::from_id(0).unwrap(); 10];
    let mut nw = 0usize;
    for c in legal.iter() {
        if card_beats(c, win_card, ls, trump_suit) {
            winners[nw] = c;
            nw += 1;
        }
    }

    if nw > 0 {
        if can_follow {
            if is_last {
                // Win and capture points with our highest-point winning card (e.g. take with 7 or A)
                let mut best = winners[0];
                for &w in &winners[1..nw] {
                    if (w.points(), std::cmp::Reverse(w.rank() as u8))
                        > (best.points(), std::cmp::Reverse(best.rank() as u8))
                    {
                        best = w;
                    }
                }
                return best;
            } else {
                // 2nd/3rd seat: play boss winner if available, else win if trick already valuable
                for &w in &winners[..nw] {
                    if is_boss(w) {
                        return w;
                    }
                }
                if table_pts >= 10 {
                    return winners[0];
                }
            }
        } else {
            // Void in led suit: cut with trump if points justify it
            if table_pts >= 10
                || (is_last && table_pts >= 3)
                || (table_pts >= 4 && my_hand.of_suit(trump_suit).len() >= 3)
            {
                // Cheapest winning trump (preserve 7/Ace of trumps unless last & safe)
                let mut best = winners[0];
                for &w in &winners[1..nw] {
                    if (w.rank() as u8) < (best.rank() as u8) {
                        best = w;
                    }
                }
                return best;
            }
        }
    }

    lowest_cost_discard(legal, trump_suit)
}

#[inline]
fn lowest_cost_discard(legal: CardSet, trump_suit: Suit) -> Card {
    let mut best: Option<Card> = None;
    for c in legal.iter() {
        let key = ((c.suit() == trump_suit) as u8, c.points(), c.rank() as u8);
        if best.map_or(true, |b| {
            let bkey = ((b.suit() == trump_suit) as u8, b.points(), b.rank() as u8);
            key < bkey
        }) {
            best = Some(c);
        }
    }
    best.unwrap()
}
