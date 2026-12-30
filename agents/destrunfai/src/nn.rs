//! Pure-Rust zero-dependency neural inference engine & 416-dim feature encoder for DestrunfAI.
//!
//! Architecture (`SuecaNet`):
//! - Input: `416` floats (32-byte / AVX2 friendly) encoding hand, trump, current trick,
//!   per-player played history, void matrix, high-card trackers, and score/threshold features.
//! - Trunk: `Linear(416 -> 256) + ReLU` + 2 Residual Blocks (`256 -> 256 -> 256`).
//! - Head 1 (`policy`): `Linear(256 -> 40)` logits over the 40 cards.
//! - Head 2 (`value7`): `Linear(256 -> 7)` logits over official Sueca match outcomes `{-4,-2,-1,0,+1,+2,+4}`.
//! - Head 3 (`belief`): `Linear(256 -> 120)` logits (`3 x 40`) predicting card ownership for
//!   relative seats `(left=1, partner=2, right=3)`.

#[cfg(not(target_arch = "wasm32"))]
use std::{fs::File, io::Read, path::Path};

use sueca_core::{Card, CardSet, Rank, Suit};

use crate::belief::BeliefState;

pub const FEAT_DIM: usize = 416;
pub const HIDDEN_DIM: usize = 256;
pub const NUM_BUCKETS: usize = 7;
/// Utility values (on the exact `dds::utility_team0` scale) for the 7 match-point buckets:
/// `{-4 (0 pts), -2 (1..29), -1 (30..59), 0 (60), +1 (61..90), +2 (91..119), +4 (120)}`.
pub const BUCKET_UTILITIES: [f32; NUM_BUCKETS] = [-860.0, -445.0, -215.0, 0.0, 215.0, 445.0, 860.0];

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn outcome_to_bucket(my_pts: u8) -> u8 {
    match my_pts {
        0 => 0,
        1..=29 => 1,
        30..=59 => 2,
        60 => 3,
        61..=90 => 4,
        91..=119 => 5,
        _ => 6,
    }
}

/// Encodes `BeliefState` from `belief.my_seat`'s relative perspective into `out` (`416` floats).
///
/// Relative seat indexing: `rel = (seat + 4 - my_seat) % 4`
/// (`0 = me`, `1 = left opp`, `2 = partner`, `3 = right opp`).
pub fn encode_features(belief: &BeliefState, out: &mut [f32; FEAT_DIM]) {
    out.fill(0.0);
    let me = belief.my_seat;
    let rel_of = |s: u8| -> usize { ((s + 4 - me) % 4) as usize };

    let mut offset = 0usize;

    // 1. My current hand (40)
    for c in belief.my_hand.iter() {
        out[offset + c.id() as usize] = 1.0;
    }
    offset += 40;

    // 2. Trump suit (4) + trump card (40) + relative trump owner (4) + trump played (1) = 49
    out[offset + belief.trump_suit as usize] = 1.0;
    offset += 4;
    out[offset + belief.trump_card.id() as usize] = 1.0;
    offset += 40;
    out[offset + rel_of(belief.trump_owner)] = 1.0;
    offset += 4;
    out[offset] = if belief.trump_played { 1.0 } else { 0.0 };
    offset += 1;

    // 3. Current trick cards by relative seat 1, 2, 3 (3 * 40 = 120) + trick_len one-hot (4) = 124
    for i in 0..(belief.trick_len as usize) {
        let rs = rel_of(belief.trick_seats[i]);
        if rs >= 1 && rs <= 3 {
            let c = belief.trick_cards[i];
            out[offset + (rs - 1) * 40 + c.id() as usize] = 1.0;
        }
    }
    offset += 120;
    out[offset + (belief.trick_len.min(3) as usize)] = 1.0;
    offset += 4;

    // 4. Played cards history by relative seat 0..4 (4 * 40 = 160)
    for s in 0..4u8 {
        let rs = rel_of(s);
        for c in belief.played_by[s as usize].iter() {
            out[offset + rs * 40 + c.id() as usize] = 1.0;
        }
    }
    offset += 160;

    // 5. Known void matrix for relative seats 1, 2, 3 (3 * 4 = 12)
    for s in 0..4u8 {
        let rs = rel_of(s);
        if rs >= 1 && rs <= 3 {
            let vm = belief.void_mask[s as usize];
            for suit_idx in 0..4usize {
                if (vm & (1u8 << suit_idx)) != 0 {
                    out[offset + (rs - 1) * 4 + suit_idx] = 1.0;
                }
            }
        }
    }
    offset += 12;

    // 6. Unseen suit counts (4) + unseen top honors (A, 7, K) per suit (12) = 16
    let unseen_bits = CardSet::FULL.bits() & !belief.played_all.bits() & !belief.my_hand.bits();
    for suit in Suit::ALL {
        let s_idx = suit as usize;
        let s_mask = (0x3FFu64) << (s_idx * 10);
        let cnt = (unseen_bits & s_mask).count_ones() as f32;
        out[offset + s_idx] = cnt / 10.0;

        let ace = Card::new(suit, Rank::Ace);
        let seven = Card::new(suit, Rank::Seven);
        let king = Card::new(suit, Rank::King);
        out[offset + 4 + s_idx * 3] = if (unseen_bits & ace.bit()) != 0 {
            1.0
        } else {
            0.0
        };
        out[offset + 4 + s_idx * 3 + 1] = if (unseen_bits & seven.bit()) != 0 {
            1.0
        } else {
            0.0
        };
        out[offset + 4 + s_idx * 3 + 2] = if (unseen_bits & king.bit()) != 0 {
            1.0
        } else {
            0.0
        };
    }
    offset += 16;

    // 7. Score & threshold context (15) -> total = 416
    let my_team = (me & 1) as usize;
    let opp_team = 1 - my_team;
    let my_pts = belief.pts[my_team] as f32;
    let opp_pts = belief.pts[opp_team] as f32;
    let hand_pts: u32 = belief.my_hand.iter().map(|c| c.points() as u32).sum();
    let my_trumps = belief.my_hand.of_suit(belief.trump_suit).len() as f32;
    let unseen_trumps =
        ((unseen_bits >> ((belief.trump_suit as usize) * 10)) & 0x3FF).count_ones() as f32;

    out[offset] = (belief.history.len() as f32) / 10.0;
    out[offset + 1] = my_pts / 120.0;
    out[offset + 2] = opp_pts / 120.0;
    out[offset + 3] = (my_pts - opp_pts) / 120.0;
    out[offset + 4] = (61.0 - my_pts).max(0.0) / 61.0;
    out[offset + 5] = (91.0 - my_pts).max(0.0) / 91.0;
    out[offset + 6] = (61.0 - opp_pts).max(0.0) / 61.0;
    out[offset + 7] = (91.0 - opp_pts).max(0.0) / 91.0;
    out[offset + 8] = if my_pts >= 61.0 { 1.0 } else { 0.0 };
    out[offset + 9] = if my_pts >= 91.0 { 1.0 } else { 0.0 };
    out[offset + 10] = if opp_pts >= 61.0 { 1.0 } else { 0.0 };
    out[offset + 11] = if opp_pts >= 91.0 { 1.0 } else { 0.0 };
    out[offset + 12] = (hand_pts as f32) / 60.0;
    out[offset + 13] = my_trumps / 10.0;
    out[offset + 14] = unseen_trumps / 10.0;
    offset += 15;

    debug_assert_eq!(offset, FEAT_DIM);
}

#[derive(Clone)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    /// Row-major `[out_dim * in_dim]` for contiguous SIMD dot products.
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LinearLayer {
    fn from_reader(in_dim: usize, out_dim: usize, cursor: &mut &[u8]) -> Result<Self, String> {
        let w = read_f32_vec(cursor, out_dim * in_dim)?;
        let b = read_f32_vec(cursor, out_dim)?;
        Ok(Self {
            in_dim,
            out_dim,
            w,
            b,
        })
    }

    #[inline]
    fn forward(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(y.len(), self.out_dim);
        for (o, out_val) in y.iter_mut().enumerate() {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            // Unrolled 8-way accumulator so LLVM emits clean AVX2 FMA vector instructions.
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let chunks = self.in_dim / 4;
            for k in 0..chunks {
                let base = k * 4;
                acc0 += row[base] * x[base];
                acc1 += row[base + 1] * x[base + 1];
                acc2 += row[base + 2] * x[base + 2];
                acc3 += row[base + 3] * x[base + 3];
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3) + self.b[o];
            for rem in (chunks * 4)..self.in_dim {
                sum += row[rem] * x[rem];
            }
            *out_val = sum;
        }
    }
}

#[derive(Clone)]
pub struct SuecaNet {
    input: LinearLayer,
    res1_fc1: LinearLayer,
    res1_fc2: LinearLayer,
    res2_fc1: LinearLayer,
    res2_fc2: LinearLayer,
    policy_head: LinearLayer,
    value_head: LinearLayer,
    belief_head: LinearLayer,
}

pub struct NetEval {
    pub policy_logits: [f32; 40],
    #[allow(dead_code)]
    pub value_probs: [f32; NUM_BUCKETS],
    /// Expected utility on the exact `[-860, +860]` scale of `dds::utility_team0` for `mover`'s team.
    pub expected_utility: f32,
    /// Logits `[3][40]` for relative hidden seats `(left=0, partner=1, right=2)`.
    pub belief_logits: [[f32; 40]; 3],
}

impl SuecaNet {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path)
            .map_err(|e| format!("Failed opening weights '{}': {}", path.display(), e))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("Failed reading weights '{}': {}", path.display(), e))?;

        Self::from_bytes(&buf)
    }

    pub fn from_bytes(mut slice: &[u8]) -> Result<Self, String> {
        if slice.len() < 8 || &slice[..4] != b"SZW2" {
            return Err("Invalid DestrunfAI weights header (expected 'SZW2')".to_string());
        }
        let version = u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]);
        if version != 1 {
            return Err(format!("Unsupported SZW2 version {}", version));
        }
        slice = &slice[8..];

        let input = LinearLayer::from_reader(FEAT_DIM, HIDDEN_DIM, &mut slice)?;
        let res1_fc1 = LinearLayer::from_reader(HIDDEN_DIM, HIDDEN_DIM, &mut slice)?;
        let res1_fc2 = LinearLayer::from_reader(HIDDEN_DIM, HIDDEN_DIM, &mut slice)?;
        let res2_fc1 = LinearLayer::from_reader(HIDDEN_DIM, HIDDEN_DIM, &mut slice)?;
        let res2_fc2 = LinearLayer::from_reader(HIDDEN_DIM, HIDDEN_DIM, &mut slice)?;
        let policy_head = LinearLayer::from_reader(HIDDEN_DIM, 40, &mut slice)?;
        let value_head = LinearLayer::from_reader(HIDDEN_DIM, NUM_BUCKETS, &mut slice)?;
        let belief_head = LinearLayer::from_reader(HIDDEN_DIM, 120, &mut slice)?;

        Ok(Self {
            input,
            res1_fc1,
            res1_fc2,
            res2_fc1,
            res2_fc2,
            policy_head,
            value_head,
            belief_head,
        })
    }

    /// Evaluates Policy + 7-Bucket Value + 3x40 Belief logits using stack buffers.
    #[inline]
    pub fn evaluate(&self, feat: &[f32; FEAT_DIM], want_belief: bool) -> NetEval {
        let mut h0 = [0.0f32; HIDDEN_DIM];
        let mut tmp = [0.0f32; HIDDEN_DIM];
        let mut h1 = [0.0f32; HIDDEN_DIM];

        self.input.forward(feat, &mut h0);
        relu_inplace(&mut h0);

        // Residual Block 1
        self.res1_fc1.forward(&h0, &mut tmp);
        relu_inplace(&mut tmp);
        self.res1_fc2.forward(&tmp, &mut h1);
        for i in 0..HIDDEN_DIM {
            h0[i] = (h0[i] + h1[i]).max(0.0);
        }

        // Residual Block 2
        self.res2_fc1.forward(&h0, &mut tmp);
        relu_inplace(&mut tmp);
        self.res2_fc2.forward(&tmp, &mut h1);
        for i in 0..HIDDEN_DIM {
            h0[i] = (h0[i] + h1[i]).max(0.0);
        }

        let mut policy_logits = [0.0f32; 40];
        self.policy_head.forward(&h0, &mut policy_logits);

        let mut v_logits = [0.0f32; NUM_BUCKETS];
        self.value_head.forward(&h0, &mut v_logits);
        let value_probs = softmax7(&v_logits);
        let mut expected_utility = 0.0f32;
        for b in 0..NUM_BUCKETS {
            expected_utility += value_probs[b] * BUCKET_UTILITIES[b];
        }

        let mut belief_logits = [[0.0f32; 40]; 3];
        if want_belief {
            let mut flat = [0.0f32; 120];
            self.belief_head.forward(&h0, &mut flat);
            belief_logits[0].copy_from_slice(&flat[0..40]);
            belief_logits[1].copy_from_slice(&flat[40..80]);
            belief_logits[2].copy_from_slice(&flat[80..120]);
        }

        NetEval {
            policy_logits,
            value_probs,
            expected_utility,
            belief_logits,
        }
    }

    /// Fast Policy + Value only evaluation for internal ISMCTS tree nodes (skips 120-dim belief head).
    #[inline]
    pub fn evaluate_pv(&self, belief: &BeliefState) -> ([f32; 40], f32) {
        let mut feat = [0.0f32; FEAT_DIM];
        encode_features(belief, &mut feat);
        let ev = self.evaluate(&feat, false);
        (ev.policy_logits, ev.expected_utility)
    }
}

#[inline]
fn relu_inplace(v: &mut [f32]) {
    for x in v.iter_mut() {
        if *x < 0.0 {
            *x = 0.0;
        }
    }
}

#[inline]
fn softmax7(logits: &[f32; NUM_BUCKETS]) -> [f32; NUM_BUCKETS] {
    let mut max_l = logits[0];
    for &l in &logits[1..] {
        if l > max_l {
            max_l = l;
        }
    }
    let mut out = [0.0f32; NUM_BUCKETS];
    let mut sum = 0.0f32;
    for i in 0..NUM_BUCKETS {
        let e = (logits[i] - max_l).exp();
        out[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for x in &mut out {
        *x *= inv;
    }
    out
}

fn read_f32_vec(cursor: &mut &[u8], count: usize) -> Result<Vec<f32>, String> {
    let bytes_needed = count * 4;
    if cursor.len() < bytes_needed {
        return Err(format!(
            "Unexpected EOF reading weights: needed {} bytes, got {}",
            bytes_needed,
            cursor.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let b = i * 4;
        out.push(f32::from_le_bytes([
            cursor[b],
            cursor[b + 1],
            cursor[b + 2],
            cursor[b + 3],
        ]));
    }
    *cursor = &cursor[bytes_needed..];
    Ok(out)
}
