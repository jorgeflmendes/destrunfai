//! Pure, zero-allocation, bitboard-backed Portuguese Sueca core engine.
//!
//! Card indexing (`0..40`): `id = suit * 10 + rank`
//! - Suits: `0 = C (Clubs)`, `1 = D (Diamonds)`, `2 = H (Hearts)`, `3 = S (Spades)`
//! - Ranks (ascending strength in Portuguese Sueca):
//!   `0 = 2 (0 pts)`, `1 = 3 (0)`, `2 = 4 (0)`, `3 = 5 (0)`, `4 = 6 (0)`,
//!   `5 = Q (2 pts)`, `6 = J (3 pts)`, `7 = K (4 pts)`, `8 = 7 (10 pts)`, `9 = A (11 pts)`.
//!
//! Teams:
//! - Team 0: Seats 0 and 2
//! - Team 1: Seats 1 and 3

use std::fmt;

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
#[repr(u8)]
pub enum Suit {
    Clubs = 0,
    Diamonds = 1,
    Hearts = 2,
    Spades = 3,
}

impl Suit {
    pub const ALL: [Suit; 4] = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Suit> {
        match v {
            0 => Some(Suit::Clubs),
            1 => Some(Suit::Diamonds),
            2 => Some(Suit::Hearts),
            3 => Some(Suit::Spades),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_char(self) -> char {
        match self {
            Suit::Clubs => 'C',
            Suit::Diamonds => 'D',
            Suit::Hearts => 'H',
            Suit::Spades => 'S',
        }
    }

    #[inline]
    pub const fn from_char(c: char) -> Option<Suit> {
        match c {
            'C' | 'c' => Some(Suit::Clubs),
            'D' | 'd' => Some(Suit::Diamonds),
            'H' | 'h' => Some(Suit::Hearts),
            'S' | 's' => Some(Suit::Spades),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
#[repr(u8)]
pub enum Rank {
    Two = 0,
    Three = 1,
    Four = 2,
    Five = 3,
    Six = 4,
    Queen = 5,
    Jack = 6,
    King = 7,
    Seven = 8,
    Ace = 9,
}

impl Rank {
    pub const ALL: [Rank; 10] = [
        Rank::Two,
        Rank::Three,
        Rank::Four,
        Rank::Five,
        Rank::Six,
        Rank::Queen,
        Rank::Jack,
        Rank::King,
        Rank::Seven,
        Rank::Ace,
    ];

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Rank> {
        match v {
            0 => Some(Rank::Two),
            1 => Some(Rank::Three),
            2 => Some(Rank::Four),
            3 => Some(Rank::Five),
            4 => Some(Rank::Six),
            5 => Some(Rank::Queen),
            6 => Some(Rank::Jack),
            7 => Some(Rank::King),
            8 => Some(Rank::Seven),
            9 => Some(Rank::Ace),
            _ => None,
        }
    }

    #[inline]
    pub const fn points(self) -> u8 {
        match self {
            Rank::Ace => 11,
            Rank::Seven => 10,
            Rank::King => 4,
            Rank::Jack => 3,
            Rank::Queen => 2,
            _ => 0,
        }
    }

    #[inline]
    pub const fn to_char(self) -> char {
        match self {
            Rank::Two => '2',
            Rank::Three => '3',
            Rank::Four => '4',
            Rank::Five => '5',
            Rank::Six => '6',
            Rank::Queen => 'Q',
            Rank::Jack => 'J',
            Rank::King => 'K',
            Rank::Seven => '7',
            Rank::Ace => 'A',
        }
    }

    #[inline]
    pub const fn from_char(c: char) -> Option<Rank> {
        match c {
            '2' => Some(Rank::Two),
            '3' => Some(Rank::Three),
            '4' => Some(Rank::Four),
            '5' => Some(Rank::Five),
            '6' => Some(Rank::Six),
            'Q' | 'q' => Some(Rank::Queen),
            'J' | 'j' => Some(Rank::Jack),
            'K' | 'k' => Some(Rank::King),
            '7' => Some(Rank::Seven),
            'A' | 'a' => Some(Rank::Ace),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Card(u8);

impl Card {
    #[inline]
    pub const fn new(suit: Suit, rank: Rank) -> Self {
        Card((suit as u8) * 10 + (rank as u8))
    }

    #[inline]
    pub const fn from_id(id: u8) -> Option<Self> {
        if id < 40 {
            Some(Card(id))
        } else {
            None
        }
    }

    #[inline]
    pub const fn id(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn suit(self) -> Suit {
        match self.0 / 10 {
            0 => Suit::Clubs,
            1 => Suit::Diamonds,
            2 => Suit::Hearts,
            _ => Suit::Spades,
        }
    }

    #[inline]
    pub const fn rank(self) -> Rank {
        match self.0 % 10 {
            0 => Rank::Two,
            1 => Rank::Three,
            2 => Rank::Four,
            3 => Rank::Five,
            4 => Rank::Six,
            5 => Rank::Queen,
            6 => Rank::Jack,
            7 => Rank::King,
            8 => Rank::Seven,
            _ => Rank::Ace,
        }
    }

    #[inline]
    pub const fn points(self) -> u8 {
        self.rank().points()
    }

    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }

    /// Parses a 2-character ASCII card token such as `"AS"`, `"7H"`, `"QC"`.
    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 2 {
            return None;
        }
        let rank = Rank::from_char(bytes[0] as char)?;
        let suit = Suit::from_char(bytes[1] as char)?;
        Some(Card::new(suit, rank))
    }

    #[inline]
    pub fn to_code(self) -> [u8; 2] {
        [self.rank().to_char() as u8, self.suit().to_char() as u8]
    }
}

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.rank().to_char(), self.suit().to_char())
    }
}

impl fmt::Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Bitboard representing a subset of the 40-card Sueca deck.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default, Debug)]
pub struct CardSet(u64);

const SUIT_MASKS: [u64; 4] = [0x3FFu64, 0x3FFu64 << 10, 0x3FFu64 << 20, 0x3FFu64 << 30];

impl CardSet {
    pub const EMPTY: CardSet = CardSet(0);
    pub const FULL: CardSet = CardSet((1u64 << 40) - 1);

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn contains(self, card: Card) -> bool {
        (self.0 & card.bit()) != 0
    }

    #[inline]
    pub fn insert(&mut self, card: Card) {
        self.0 |= card.bit();
    }

    #[inline]
    pub fn remove(&mut self, card: Card) -> bool {
        let had = self.contains(card);
        self.0 &= !card.bit();
        had
    }

    #[inline]
    pub const fn of_suit(self, suit: Suit) -> CardSet {
        CardSet(self.0 & SUIT_MASKS[suit as usize])
    }

    #[inline]
    pub const fn legal_moves(self, led_suit: Option<Suit>) -> CardSet {
        match led_suit {
            None => self,
            Some(s) => {
                let in_suit = self.of_suit(s);
                if in_suit.is_empty() {
                    self
                } else {
                    in_suit
                }
            }
        }
    }

    #[inline]
    pub fn iter(self) -> CardSetIter {
        CardSetIter(self.0)
    }

    #[inline]
    pub fn lowest(self) -> Option<Card> {
        if self.0 == 0 {
            None
        } else {
            Some(Card(self.0.trailing_zeros() as u8))
        }
    }

    #[inline]
    pub fn highest(self) -> Option<Card> {
        if self.0 == 0 {
            None
        } else {
            Some(Card((63 - self.0.leading_zeros()) as u8))
        }
    }
}

pub struct CardSetIter(u64);

impl Iterator for CardSetIter {
    type Item = Card;

    #[inline]
    fn next(&mut self) -> Option<Card> {
        if self.0 == 0 {
            return None;
        }
        let tz = self.0.trailing_zeros() as u8;
        self.0 &= self.0 - 1;
        Some(Card(tz))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count_ones() as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for CardSetIter {}

#[inline]
pub const fn team_of(seat: u8) -> usize {
    (seat & 1) as usize
}

/// Returns whether `challenger` beats `current_best` given `led_suit` and `trump_suit`.
#[inline]
pub const fn card_beats(
    challenger: Card,
    current_best: Card,
    led_suit: Suit,
    trump_suit: Suit,
) -> bool {
    let cs = challenger.suit() as u8;
    let bs = current_best.suit() as u8;
    let ts = trump_suit as u8;
    let ls = led_suit as u8;

    if cs == bs {
        return (challenger.rank() as u8) > (current_best.rank() as u8);
    }
    if cs == ts {
        return true;
    }
    if bs == ts {
        return false;
    }
    cs == ls && bs != ls
}

/// Deterministic fast SplitMix64 PRNG for reproducible deals and native agents.
#[derive(Clone, Debug)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }
}

#[derive(Clone, Debug)]
pub struct Deal {
    pub hands: [CardSet; 4],
    pub trump_card: Card,
    pub trump_owner: u8,
    pub first_leader: u8,
}

impl Deal {
    /// Generates a uniform random 40-card Sueca deal.
    ///
    /// Standard Portuguese Sueca convention:
    /// - `dealer` is `trump_owner` (reveals their bottom/trump card, which stays in their hand).
    /// - `first_leader = (dealer + 1) % 4`.
    pub fn random(rng: &mut FastRng, dealer: u8) -> Self {
        let mut deck = [0u8; 40];
        for (i, slot) in deck.iter_mut().enumerate() {
            *slot = i as u8;
        }
        // Fisher-Yates shuffle
        for i in (1..40).rev() {
            let j = rng.gen_range(i + 1);
            deck.swap(i, j);
        }

        let mut hands = [CardSet::EMPTY; 4];
        for seat in 0..4 {
            for k in 0..10 {
                hands[seat].insert(Card(deck[seat * 10 + k]));
            }
        }

        let trump_owner = dealer % 4;
        // Take the last card dealt to `trump_owner` as the exposed trump card.
        let trump_card = Card(deck[(trump_owner as usize) * 10 + 9]);
        let first_leader = (trump_owner + 1) % 4;

        Self {
            hands,
            trump_card,
            trump_owner,
            first_leader,
        }
    }

    /// Rotates every hand, trump owner, and first leader by `shift` seats (`1..=3`).
    /// Used for duplicate deals: `shift = 1` swaps Team 0 and Team 1 roles with identical cards.
    pub fn rotated(&self, shift: u8) -> Self {
        let s = (shift % 4) as usize;
        let mut hands = [CardSet::EMPTY; 4];
        for seat in 0..4 {
            hands[(seat + s) % 4] = self.hands[seat];
        }
        Self {
            hands,
            trump_card: self.trump_card,
            trump_owner: (self.trump_owner + shift) % 4,
            first_leader: (self.first_leader + shift) % 4,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TrickResult {
    pub winner: u8,
    pub winning_team: usize,
    pub points: u8,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GameOutcome {
    pub card_points: [u8; 2],
    pub match_points: [u8; 2],
}

impl GameOutcome {
    /// Standard Portuguese Sueca match points:
    /// - 120 pts (Bandeira): 4 match points
    /// - 91..=119 pts (Capote): 2 match points
    /// - 61..=90 pts (Normal win): 1 match point
    /// - 60 pts (Draw): 0 match points each
    #[inline]
    pub const fn from_card_points(card_points: [u8; 2]) -> Self {
        let mp0 = match card_points[0] {
            120 => 4,
            91..=119 => 2,
            61..=90 => 1,
            _ => 0,
        };
        let mp1 = match card_points[1] {
            120 => 4,
            91..=119 => 2,
            61..=90 => 1,
            _ => 0,
        };
        Self {
            card_points,
            match_points: [mp0, mp1],
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub hands: [CardSet; 4],
    pub trump_card: Card,
    pub trump_suit: Suit,
    pub trump_owner: u8,
    pub trick_index: u8,
    pub trick_leader: u8,
    pub to_move: u8,
    pub trick_cards: [Option<Card>; 4],
    pub trick_seats: [u8; 4],
    pub trick_len: u8,
    pub points: [u8; 2],
}

impl GameState {
    pub fn from_deal(deal: &Deal) -> Self {
        Self {
            hands: deal.hands,
            trump_card: deal.trump_card,
            trump_suit: deal.trump_card.suit(),
            trump_owner: deal.trump_owner,
            trick_index: 0,
            trick_leader: deal.first_leader,
            to_move: deal.first_leader,
            trick_cards: [None; 4],
            trick_seats: [0; 4],
            trick_len: 0,
            points: [0, 0],
        }
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.trick_index >= 10
    }

    #[inline]
    pub fn led_suit(&self) -> Option<Suit> {
        if self.trick_len == 0 {
            None
        } else {
            self.trick_cards[0].map(|c| c.suit())
        }
    }

    #[inline]
    pub fn legal_moves(&self) -> CardSet {
        if self.is_finished() {
            return CardSet::EMPTY;
        }
        self.hands[self.to_move as usize].legal_moves(self.led_suit())
    }

    /// Plays `card` for `self.to_move`. Returns `Ok(Some(TrickResult))` if the trick completed.
    pub fn play(&mut self, card: Card) -> Result<Option<TrickResult>, String> {
        if self.is_finished() {
            return Err("Game is already finished".to_string());
        }
        let seat = self.to_move;
        let legal = self.legal_moves();
        if !legal.contains(card) {
            return Err(format!(
                "Illegal move {} by seat {} (led_suit={:?}, hand_has_card={})",
                card,
                seat,
                self.led_suit(),
                self.hands[seat as usize].contains(card)
            ));
        }

        self.hands[seat as usize].remove(card);
        let idx = self.trick_len as usize;
        self.trick_cards[idx] = Some(card);
        self.trick_seats[idx] = seat;
        self.trick_len += 1;

        if self.trick_len < 4 {
            self.to_move = (seat + 1) % 4;
            return Ok(None);
        }

        // Resolve completed trick
        let led_suit = self.trick_cards[0].unwrap().suit();
        let mut best_idx = 0usize;
        let mut best_card = self.trick_cards[0].unwrap();
        let mut trick_pts = best_card.points();

        for i in 1..4 {
            let c = self.trick_cards[i].unwrap();
            trick_pts += c.points();
            if card_beats(c, best_card, led_suit, self.trump_suit) {
                best_card = c;
                best_idx = i;
            }
        }

        let winner = self.trick_seats[best_idx];
        let winning_team = team_of(winner);
        self.points[winning_team] += trick_pts;

        self.trick_index += 1;
        self.trick_len = 0;
        self.trick_cards = [None; 4];
        self.trick_leader = winner;
        self.to_move = winner;

        Ok(Some(TrickResult {
            winner,
            winning_team,
            points: trick_pts,
        }))
    }

    pub fn outcome(&self) -> Option<GameOutcome> {
        if self.is_finished() {
            Some(GameOutcome::from_card_points(self.points))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deck_has_40_cards_and_120_points() {
        assert_eq!(CardSet::FULL.len(), 40);
        let total: u32 = CardSet::FULL.iter().map(|c| c.points() as u32).sum();
        assert_eq!(total, 120);
    }

    #[test]
    fn portuguese_sueca_rank_ordering() {
        // A > 7 > K > J > Q > 6 > 5 > 4 > 3 > 2
        assert!(Rank::Ace > Rank::Seven);
        assert!(Rank::Seven > Rank::King);
        assert!(Rank::King > Rank::Jack);
        assert!(Rank::Jack > Rank::Queen);
        assert!(Rank::Queen > Rank::Six);

        let jh = Card::parse("JH").unwrap();
        let qh = Card::parse("QH").unwrap();
        let seven_h = Card::parse("7H").unwrap();
        let kh = Card::parse("KH").unwrap();
        let two_s = Card::parse("2S").unwrap();

        assert!(card_beats(jh, qh, Suit::Hearts, Suit::Spades));
        assert!(!card_beats(qh, jh, Suit::Hearts, Suit::Spades));
        assert!(card_beats(seven_h, kh, Suit::Hearts, Suit::Spades));
        // Trump 2S beats non-trump 7H
        assert!(card_beats(two_s, seven_h, Suit::Hearts, Suit::Spades));
        assert!(!card_beats(seven_h, two_s, Suit::Hearts, Suit::Spades));
    }

    #[test]
    fn card_roundtrip_parsing() {
        for id in 0..40u8 {
            let c = Card::from_id(id).unwrap();
            let s = c.to_string();
            assert_eq!(Card::parse(&s), Some(c));
        }
    }

    #[test]
    fn full_random_game_sums_to_120_points() {
        let mut rng = FastRng::new(42);
        for d in 0..50 {
            let deal = Deal::random(&mut rng, (d % 4) as u8);
            assert!(deal.hands[deal.trump_owner as usize].contains(deal.trump_card));
            let mut state = GameState::from_deal(&deal);
            while !state.is_finished() {
                let legal = state.legal_moves();
                let card = legal.lowest().unwrap();
                state.play(card).unwrap();
            }
            let out = state.outcome().unwrap();
            assert_eq!(out.card_points[0] + out.card_points[1], 120);
        }
    }

    #[test]
    fn duplicate_rotation_preserves_hands_and_swaps_teams() {
        let mut rng = FastRng::new(12345);
        let deal = Deal::random(&mut rng, 0);
        let rot = deal.rotated(1);
        assert_eq!(rot.hands[1], deal.hands[0]);
        assert_eq!(rot.hands[2], deal.hands[1]);
        assert_eq!(rot.hands[3], deal.hands[2]);
        assert_eq!(rot.hands[0], deal.hands[3]);
        assert_eq!(rot.trump_card, deal.trump_card);
        assert_eq!(rot.trump_owner, 1);
        assert_eq!(rot.first_leader, 2);
        assert!(rot.hands[rot.trump_owner as usize].contains(rot.trump_card));
    }

    #[test]
    fn match_points_boundaries() {
        assert_eq!(GameOutcome::from_card_points([60, 60]).match_points, [0, 0]);
        assert_eq!(GameOutcome::from_card_points([61, 59]).match_points, [1, 0]);
        assert_eq!(GameOutcome::from_card_points([90, 30]).match_points, [1, 0]);
        assert_eq!(GameOutcome::from_card_points([91, 29]).match_points, [2, 0]);
        assert_eq!(GameOutcome::from_card_points([119, 1]).match_points, [2, 0]);
        assert_eq!(GameOutcome::from_card_points([120, 0]).match_points, [4, 0]);
    }
}
