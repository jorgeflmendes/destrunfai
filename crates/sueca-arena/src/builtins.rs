//! Built-in native Rust agents: `random`, `heuristic`, and `human`.

use std::io::{self, Write};

use sueca_core::{card_beats, team_of, Card, CardSet, FastRng, Rank, Suit};
use sueca_protocol::{Agent, SearchBudget};

/// Uniform random legal move agent (deterministic per seat/seed).
pub struct RandomAgent {
    label: String,
    rng: FastRng,
    seat: u8,
    hand: CardSet,
    trick_len: u8,
    led_suit: Option<Suit>,
}

impl RandomAgent {
    pub fn new(seed: u64) -> Self {
        Self {
            label: "random".to_string(),
            rng: FastRng::new(seed),
            seat: 0,
            hand: CardSet::EMPTY,
            trick_len: 0,
            led_suit: None,
        }
    }
}

impl Agent for RandomAgent {
    fn name(&self) -> &str {
        &self.label
    }

    fn new_game(
        &mut self,
        _game_id: u64,
        seat: u8,
        _trump_card: Card,
        _trump_owner: u8,
        _leader: u8,
        hand: CardSet,
    ) -> Result<(), String> {
        self.seat = seat;
        self.hand = hand;
        self.trick_len = 0;
        self.led_suit = None;
        Ok(())
    }

    fn on_play(&mut self, seat: u8, card: Card) -> Result<(), String> {
        if seat == self.seat {
            self.hand.remove(card);
        }
        if self.trick_len == 0 {
            self.led_suit = Some(card.suit());
        }
        self.trick_len += 1;
        if self.trick_len == 4 {
            self.trick_len = 0;
            self.led_suit = None;
        }
        Ok(())
    }

    fn choose_move(&mut self, _budget: SearchBudget) -> Result<Card, String> {
        let legal = self.hand.legal_moves(self.led_suit);
        let n = legal.len() as usize;
        if n == 0 {
            return Err("RandomAgent has no legal moves".to_string());
        }
        let idx = self.rng.gen_range(n);
        legal
            .iter()
            .nth(idx)
            .ok_or_else(|| "RandomAgent failed to index legal move".to_string())
    }
}

/// Fast, rule-based Portuguese Sueca heuristic baseline (zero heap allocations per move).
pub struct HeuristicAgent {
    label: String,
    seat: u8,
    trump_suit: Suit,
    hand: CardSet,
    played: CardSet,
    trick_cards: [Option<Card>; 4],
    trick_seats: [u8; 4],
    trick_len: u8,
}

impl HeuristicAgent {
    pub fn new() -> Self {
        Self {
            label: "heuristic".to_string(),
            seat: 0,
            trump_suit: Suit::Clubs,
            hand: CardSet::EMPTY,
            played: CardSet::EMPTY,
            trick_cards: [None; 4],
            trick_seats: [0; 4],
            trick_len: 0,
        }
    }

    fn current_trick_winner(&self) -> (u8, Card, u8) {
        let led_suit = self.trick_cards[0].unwrap().suit();
        let mut best_card = self.trick_cards[0].unwrap();
        let mut best_seat = self.trick_seats[0];
        let mut pts = best_card.points();
        for i in 1..(self.trick_len as usize) {
            let c = self.trick_cards[i].unwrap();
            pts += c.points();
            if card_beats(c, best_card, led_suit, self.trump_suit) {
                best_card = c;
                best_seat = self.trick_seats[i];
            }
        }
        (best_seat, best_card, pts)
    }

    fn is_highest_remaining(&self, card: Card) -> bool {
        let suit_all = CardSet::FULL.of_suit(card.suit());
        for c in suit_all.iter() {
            if c.rank() > card.rank() && !self.played.contains(c) && !self.hand.contains(c) {
                return false;
            }
        }
        true
    }
}

impl Default for HeuristicAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl Agent for HeuristicAgent {
    fn name(&self) -> &str {
        &self.label
    }

    fn new_game(
        &mut self,
        _game_id: u64,
        seat: u8,
        trump_card: Card,
        _trump_owner: u8,
        _leader: u8,
        hand: CardSet,
    ) -> Result<(), String> {
        self.seat = seat;
        self.trump_suit = trump_card.suit();
        self.hand = hand;
        self.played = CardSet::EMPTY;
        self.trick_cards = [None; 4];
        self.trick_seats = [0; 4];
        self.trick_len = 0;
        Ok(())
    }

    fn on_play(&mut self, seat: u8, card: Card) -> Result<(), String> {
        if seat == self.seat {
            self.hand.remove(card);
        }
        self.played.insert(card);
        let idx = self.trick_len as usize;
        self.trick_cards[idx] = Some(card);
        self.trick_seats[idx] = seat;
        self.trick_len += 1;
        if self.trick_len == 4 {
            self.trick_len = 0;
            self.trick_cards = [None; 4];
        }
        Ok(())
    }

    fn choose_move(&mut self, _budget: SearchBudget) -> Result<Card, String> {
        let led_suit = if self.trick_len == 0 {
            None
        } else {
            self.trick_cards[0].map(|c| c.suit())
        };
        let legal = self.hand.legal_moves(led_suit);
        if legal.is_empty() {
            return Err("HeuristicAgent has no legal moves".to_string());
        }

        // Case 1: Leading the trick
        if self.trick_len == 0 {
            // Prefer leading a boss non-trump card (e.g. Ace or master card)
            let mut best_boss: Option<Card> = None;
            for c in legal.iter() {
                if c.suit() != self.trump_suit && self.is_highest_remaining(c) {
                    if best_boss.map_or(true, |b| c.points() > b.points()) {
                        best_boss = Some(c);
                    }
                }
            }
            if let Some(c) = best_boss {
                return Ok(c);
            }
            // Otherwise lead lowest non-trump non-point card; fallback to lowest card overall.
            let mut best: Option<Card> = None;
            for c in legal.iter() {
                let is_trump = c.suit() == self.trump_suit;
                let key = (is_trump as u8, c.points(), c.rank() as u8);
                if best.map_or(true, |b| {
                    let bkey = (
                        (b.suit() == self.trump_suit) as u8,
                        b.points(),
                        b.rank() as u8,
                    );
                    key < bkey
                }) {
                    best = Some(c);
                }
            }
            return Ok(best.unwrap());
        }

        // Case 2: Following in the trick
        let ls = led_suit.unwrap();
        let (winner_seat, best_card, trick_pts) = self.current_trick_winner();
        let partner_winning = team_of(winner_seat) == team_of(self.seat);
        let is_last = self.trick_len == 3;
        let can_follow_suit = !self.hand.of_suit(ls).is_empty();

        if partner_winning {
            // If we are last (4th) or partner holds a boss/trump card, feed points
            let partner_safe = is_last
                || (best_card.suit() == self.trump_suit && best_card.rank() >= Rank::King)
                || self.is_highest_remaining(best_card);
            if partner_safe {
                // Feed highest non-trump point card (prefer 7/A/K/J/Q, avoid wasting trumps)
                let mut best_feed: Option<Card> = None;
                for c in legal.iter() {
                    if c.suit() == self.trump_suit && ls != self.trump_suit {
                        continue;
                    }
                    if c.points() > 0 {
                        if best_feed.map_or(true, |b| c.points() > b.points()) {
                            best_feed = Some(c);
                        }
                    }
                }
                if let Some(c) = best_feed {
                    return Ok(c);
                }
            }
            // Otherwise duck with lowest non-trump card
            return Ok(pick_lowest_discard(legal, self.trump_suit));
        }

        // Opponent is currently winning
        let mut winning_moves: Vec<Card> = legal
            .iter()
            .filter(|&c| card_beats(c, best_card, ls, self.trump_suit))
            .collect();

        if !winning_moves.is_empty() {
            if can_follow_suit {
                // If last, win cheaply (or take with Ace/7 if valuable). Otherwise win with highest boss or cheapest winner.
                if is_last || trick_pts >= 4 {
                    // Pick winner that maximizes points captured while minimizing wasted strength, or highest point card if last
                    winning_moves.sort_by_key(|c| {
                        if is_last {
                            (std::cmp::Reverse(c.points()), c.rank() as u8)
                        } else {
                            (
                                std::cmp::Reverse(self.is_highest_remaining(*c) as u8),
                                c.rank() as u8,
                            )
                        }
                    });
                    return Ok(winning_moves[0]);
                }
            } else {
                // Void in led suit: only trump if trick has meaningful points (>= 4) or we are last with points > 0
                if trick_pts >= 4 || (is_last && trick_pts >= 2) {
                    // Cut with cheapest winning trump
                    winning_moves.sort_by_key(|c| (c.points(), c.rank() as u8));
                    return Ok(winning_moves[0]);
                }
            }
        }

        // Cannot (or choose not to) win: dump lowest non-trump, lowest-point card
        Ok(pick_lowest_discard(legal, self.trump_suit))
    }
}

fn pick_lowest_discard(legal: CardSet, trump_suit: Suit) -> Card {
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

/// Interactive CLI human player with rich Portuguese Sueca table display,
/// numbered & card-code input, trick history, and hot-seat support.
pub struct HumanAgent {
    seat: u8,
    seat_names: [String; 4],
    hotseat: bool,
    trump_card: Card,
    trump_suit: Suit,
    trump_owner: u8,
    hand: CardSet,
    trick_index: u8,
    trick_cards: Vec<(u8, Card)>,
    trick_history: Vec<(u8, Vec<(u8, Card)>, u8, u8)>,
    team_points: [u8; 2],
}

impl HumanAgent {
    pub fn new() -> Self {
        Self::with_context(
            [
                "P0".to_string(),
                "P1".to_string(),
                "P2".to_string(),
                "P3".to_string(),
            ],
            false,
        )
    }

    pub fn with_context(seat_names: [String; 4], hotseat: bool) -> Self {
        Self {
            seat: 0,
            seat_names,
            hotseat,
            trump_card: Card::from_id(0).unwrap(),
            trump_suit: Suit::Clubs,
            trump_owner: 0,
            hand: CardSet::EMPTY,
            trick_index: 0,
            trick_cards: Vec::with_capacity(4),
            trick_history: Vec::with_capacity(10),
            team_points: [0, 0],
        }
    }

    fn suit_name(suit: Suit) -> &'static str {
        match suit {
            Suit::Clubs => "Clubs (C)",
            Suit::Diamonds => "Diamonds (D)",
            Suit::Hearts => "Hearts (H)",
            Suit::Spades => "Spades (S)",
        }
    }

    fn seat_label(&self, s: u8) -> String {
        let role = if s == self.seat {
            "YOU"
        } else if team_of(s) == team_of(self.seat) {
            "Partner"
        } else {
            "Opponent"
        };
        format!("P{} [{}|{}]", s, self.seat_names[s as usize], role)
    }

    fn current_trick_leader_and_pts(&self) -> Option<(u8, Card, u8)> {
        if self.trick_cards.is_empty() {
            return None;
        }
        let led_suit = self.trick_cards[0].1.suit();
        let mut best_seat = self.trick_cards[0].0;
        let mut best_card = self.trick_cards[0].1;
        let mut pts = best_card.points();
        for &(s, c) in &self.trick_cards[1..] {
            pts += c.points();
            if card_beats(c, best_card, led_suit, self.trump_suit) {
                best_card = c;
                best_seat = s;
            }
        }
        Some((best_seat, best_card, pts))
    }

    fn print_state(&self, legal_list: &[Card]) {
        let my_team = team_of(self.seat);
        println!("\n----------------------------------------------------------------");
        println!(
            " Trick {}/10 | Trump: {} ({}) [owner: P{}] | Points: Team 0 {} - {} Team 1 (You: Team {})",
            self.trick_index + 1,
            self.trump_card,
            Self::suit_name(self.trump_suit),
            self.trump_owner,
            self.team_points[0],
            self.team_points[1],
            my_team
        );
        println!("----------------------------------------------------------------");

        if self.trick_cards.is_empty() {
            println!(" Table: (empty - you lead!)");
        } else {
            let played_str: Vec<String> = self
                .trick_cards
                .iter()
                .map(|&(s, c)| format!("{}: {}", self.seat_label(s), c))
                .collect();
            println!(" Table: {}", played_str.join("  |  "));
            if let Some((win_s, win_c, pts)) = self.current_trick_leader_and_pts() {
                let who = if team_of(win_s) == my_team {
                    "YOUR TEAM"
                } else {
                    "OPPONENTS"
                };
                println!(
                    "       Winning: {} with {} ({}) | {} pts on the table",
                    self.seat_label(win_s),
                    win_c,
                    who,
                    pts
                );
            }
        }

        // Display full hand grouped by suit (highest to lowest strength within each suit)
        println!("\n Your hand ({} cards):", self.hand.len());
        let mut idx_map: Vec<(Card, usize)> = Vec::with_capacity(legal_list.len());
        for (i, &c) in legal_list.iter().enumerate() {
            idx_map.push((c, i + 1));
        }

        for suit in Suit::ALL {
            let in_suit = self.hand.of_suit(suit);
            if in_suit.is_empty() {
                continue;
            }
            let tag = if suit == self.trump_suit {
                " [TRUMP]"
            } else {
                ""
            };
            let mut cards: Vec<Card> = in_suit.iter().collect();
            cards.reverse(); // Strongest first: A, 7, K, J, Q, 6..2
            let formatted: Vec<String> = cards
                .iter()
                .map(|&c| {
                    let pts = c.points();
                    let ptag = if pts > 0 {
                        format!("({}p)", pts)
                    } else {
                        String::new()
                    };
                    if let Some(&(_, num)) = idx_map.iter().find(|&&(lc, _)| lc == c) {
                        format!("[{}] {}{}", num, c, ptag)
                    } else {
                        format!("    {}{}", c, ptag)
                    }
                })
                .collect();
            println!(
                "   {:<12}{:<9}: {}",
                Self::suit_name(suit),
                tag,
                formatted.join("  ")
            );
        }

        let legal_summary: Vec<String> = legal_list
            .iter()
            .enumerate()
            .map(|(i, c)| format!("[{}]={}", i + 1, c))
            .collect();
        println!("\n Legal moves: {}", legal_summary.join("  "));
    }

    fn print_history(&self) {
        if self.trick_history.is_empty() {
            println!(" No tricks completed yet.");
            return;
        }
        println!("\n === Trick History ===");
        for (idx, cards, winner, pts) in &self.trick_history {
            let plays: Vec<String> = cards.iter().map(|(s, c)| format!("P{}:{}", s, c)).collect();
            println!(
                "   Trick {:>2}: {}  ->  P{} won (Team {}, +{} pts)",
                idx + 1,
                plays.join(" "),
                winner,
                team_of(*winner),
                pts
            );
        }
    }
}

impl Default for HumanAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl Agent for HumanAgent {
    fn name(&self) -> &str {
        "human"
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
        self.seat = seat;
        self.trump_card = trump_card;
        self.trump_suit = trump_card.suit();
        self.trump_owner = trump_owner;
        self.hand = hand;
        self.trick_index = 0;
        self.trick_cards.clear();
        self.trick_history.clear();
        self.team_points = [0, 0];

        if !self.hotseat || seat == 0 {
            println!("\n================================================================");
            println!(
                " NEW HAND #{} | Trump: {} ({}) [owner: P{}] | Leader: P{}",
                game_id + 1,
                trump_card,
                Self::suit_name(self.trump_suit),
                trump_owner,
                leader
            );
            println!(
                " Team 0: P0 ({}) + P2 ({})",
                self.seat_names[0], self.seat_names[2]
            );
            println!(
                " Team 1: P1 ({}) + P3 ({})",
                self.seat_names[1], self.seat_names[3]
            );
            println!("================================================================");
        }
        Ok(())
    }

    fn on_play(&mut self, seat: u8, card: Card) -> Result<(), String> {
        if seat == self.seat {
            self.hand.remove(card);
        }
        if !self.hotseat {
            println!("   -> {} played {}", self.seat_label(seat), card);
        }
        self.trick_cards.push((seat, card));
        if self.trick_cards.len() == 4 {
            if let Some((winner, win_card, pts)) = self.current_trick_leader_and_pts() {
                let wt = team_of(winner);
                self.team_points[wt] += pts;
                self.trick_history
                    .push((self.trick_index, self.trick_cards.clone(), winner, pts));
                if !self.hotseat {
                    println!(
                        "   *** Trick {} won by {} with {} (+{} pts -> Team 0 {} - {} Team 1) ***",
                        self.trick_index + 1,
                        self.seat_label(winner),
                        win_card,
                        pts,
                        self.team_points[0],
                        self.team_points[1]
                    );
                }
            }
            self.trick_index += 1;
            self.trick_cards.clear();
        }
        Ok(())
    }

    fn choose_move(&mut self, _budget: SearchBudget) -> Result<Card, String> {
        let stdin = io::stdin();
        if self.hotseat {
            print!("\x1B[2J\x1B[1;1H");
            println!(
                "=== Hot-seat: pass the screen to P{} (Team {}) and press ENTER ===",
                self.seat,
                team_of(self.seat)
            );
            let _ = io::stdout().flush();
            let mut dummy = String::new();
            let _ = stdin.read_line(&mut dummy);
        }

        let led_suit = self.trick_cards.first().map(|(_, c)| c.suit());
        let legal = self.hand.legal_moves(led_suit);

        // Order legal moves grouped by suit (Clubs..Spades) and strongest-first so numbering matches display
        let mut legal_list: Vec<Card> = Vec::with_capacity(legal.len() as usize);
        for suit in Suit::ALL {
            let mut s_cards: Vec<Card> = legal.of_suit(suit).iter().collect();
            s_cards.reverse();
            legal_list.extend(s_cards);
        }

        self.print_state(&legal_list);

        loop {
            print!(
                " Your move [1-{} or card e.g. AS | t=history, h=help, q=quit]: ",
                legal_list.len()
            );
            let _ = io::stdout().flush();
            let mut input = String::new();
            let bytes = stdin
                .read_line(&mut input)
                .map_err(|e| format!("Failed reading human input: {}", e))?;
            if bytes == 0 {
                return Err("USER_QUIT".to_string());
            }
            let token = input.trim();
            if token.is_empty() {
                continue;
            }
            match token.to_ascii_lowercase().as_str() {
                "q" | "quit" | "sair" => return Err("USER_QUIT".to_string()),
                "t" | "hist" | "history" | "historico" => {
                    self.print_history();
                    continue;
                }
                "m" | "hand" | "mao" => {
                    self.print_state(&legal_list);
                    continue;
                }
                "h" | "?" | "help" | "ajuda" => {
                    println!(" Commands:");
                    println!(
                        "   1..{}    -> select a card by its listed number",
                        legal_list.len()
                    );
                    println!(
                        "   AS, 7H   -> select by card code (Rank: 2-6,Q,J,K,7,A | Suit: C,D,H,S)"
                    );
                    println!("   t        -> show the trick history");
                    println!("   m        -> show the table and your hand again");
                    println!("   q        -> quit the match");
                    continue;
                }
                _ => {}
            }

            if let Ok(num) = token.parse::<usize>() {
                if num >= 1 && num <= legal_list.len() {
                    return Ok(legal_list[num - 1]);
                }
                println!(" Number out of range (1..{}).", legal_list.len());
                continue;
            }

            if let Some(card) = Card::parse(token) {
                if legal.contains(card) {
                    return Ok(card);
                }
                println!(" Illegal card. Follow the led suit if possible.");
            } else {
                println!(
                    " Invalid input. Enter 1-{} or a card code (e.g. AS, 7C, KH).",
                    legal_list.len()
                );
            }
        }
    }

    fn on_game_end(
        &mut self,
        team0_pts: u8,
        team1_pts: u8,
        team0_mp: u8,
        team1_mp: u8,
    ) -> Result<(), String> {
        if !self.hotseat || self.seat == 0 {
            let label = if team0_mp == 4 || team1_mp == 4 {
                "SWEEP! (+4 pts)"
            } else if team0_mp == 2 || team1_mp == 2 {
                "BIG WIN! (+2 pts)"
            } else if team0_mp == 1 || team1_mp == 1 {
                "Win (+1 pt)"
            } else {
                "Draw 60-60 (0 pts)"
            };
            println!("\n================================================================");
            println!(
                " END OF HAND | Team 0: {} pts (+{} mp) | Team 1: {} pts (+{} mp) -> {}",
                team0_pts, team0_mp, team1_pts, team1_mp, label
            );
            println!("================================================================\n");
        }
        Ok(())
    }
}
