use std::io::{self, BufRead};
use std::time::{Duration, Instant};
use sueca::{MCTSAgent, Player};
use sueca_core::{card_beats, Card, CardSet, Deal, GameState};
use sueca_solver::pimc::solve_pimc;

struct View {
    seat: u8,
    state: GameState,
    played: CardSet,
    voids: [u8; 4],
    sizes: [u8; 4],
    won: u8,
}

impl View {
    fn new(fields: &[&str]) -> Self {
        let seat = fields[2].parse::<u8>().unwrap();
        let mut hands = [CardSet::EMPTY; 4];
        for token in &fields[6..] {
            hands[seat as usize].insert(Card::parse(token).unwrap());
        }
        let deal = Deal {
            hands,
            trump_card: Card::parse(fields[3]).unwrap(),
            trump_owner: fields[4].parse().unwrap(),
            first_leader: fields[5].parse().unwrap(),
        };
        Self {
            seat,
            state: GameState::from_deal(&deal),
            played: CardSet::EMPTY,
            voids: [0; 4],
            sizes: [10; 4],
            won: 0,
        }
    }

    fn play(&mut self, seat: u8, card: Card) {
        let s = &mut self.state;
        assert_eq!(seat, s.to_move);
        if let Some(lead) = s.led_suit() {
            if lead != card.suit() {
                self.voids[seat as usize] |= 1 << lead as u8;
            }
        }
        if seat != self.seat {
            s.hands[seat as usize].insert(card);
        }
        self.sizes[seat as usize] -= 1;
        self.played.insert(card);
        if let Some(trick) = s.play(card).unwrap() {
            self.won |= 1 << trick.winning_team;
        }
    }

    // Both solvers advance seats backwards. Put the acting player at zero
    // because SuecaNN maximizes the score of the even seats.
    fn local(&self, seat: u8) -> usize {
        ((self.seat + 4 - seat) % 4) as usize
    }

    fn kitsune(&self, worlds: u8, iterations: u32) -> Card {
        let s = &self.state;
        let encode = |c: Card| c.rank() as u8 * 4 + c.suit() as u8;
        let mut game = sueca::GameState::new();
        game.dealer = Player::from_index(self.local(s.trump_owner));
        game.trump = sueca::Suit::from_index(s.trump_suit as usize);
        if !self.played.contains(s.trump_card) {
            game.trump_card = encode(s.trump_card);
        }
        game.score = s.points[self.seat as usize % 2];
        game.four = if self.seat % 2 == 0 {
            self.won
        } else {
            (self.won >> 1) | ((self.won & 1) << 1)
        };
        game.lead_suit = s.led_suit().map_or(4, |suit| suit as u8);
        for i in 0..s.trick_len as usize {
            game.current_trick[self.local(s.trick_seats[i])] = encode(s.trick_cards[i].unwrap());
        }
        // generate_world pools all hidden cards and uses only the seat counts.
        let hand = s.hands[self.seat as usize];
        let mut unseen = CardSet::FULL
            .iter()
            .filter(|&c| !hand.contains(c) && !self.played.contains(c));
        for seat in 0..4 {
            let idx = self.local(seat);
            game.voids |= (self.voids[seat as usize] as u16) << (4 * idx);
            let add = |mask, c| mask | (1u64 << encode(c));
            game.player_hands[idx] = if idx == 0 {
                hand.iter().fold(0, add)
            } else {
                unseen
                    .by_ref()
                    .take(self.sizes[seat as usize] as usize)
                    .fold(0, add)
            };
        }
        let mut agent = MCTSAgent::new(1.41, iterations, worlds, Player::North);
        let id = agent.play_mcts(&game, game.legal_moves(Player::North));
        Card::from_id(id % 4 * 10 + id / 4).unwrap()
    }

    fn suecann(&self, worlds: usize, depth: u8, budget: Duration) -> Card {
        let start = Instant::now();
        let s = &self.state;
        let mut trick = Vec::new();
        let mut winner = 0;
        let mut best = None;
        for i in 0..s.trick_len as usize {
            let card = s.trick_cards[i].unwrap();
            trick.push(card.id());
            if best.is_none_or(|b| card_beats(card, b, s.led_suit().unwrap(), s.trump_suit)) {
                best = Some(card);
                winner = self.local(s.trick_seats[i]) as u8;
            }
        }
        let team = self.seat as usize % 2;
        let hand = s.hands[self.seat as usize].bits();
        let mut totals = [0.0; 40];
        let seed = hand ^ self.played.bits().rotate_left(17);
        // Fixed batches disable the training filter that discards close decisions.
        for offset in (0..worlds).step_by(4) {
            let batch = (worlds - offset).min(4);
            let results = solve_pimc(
                0,
                hand,
                self.played.bits(),
                std::array::from_fn(|i| self.voids[self.local(i as u8)]),
                std::array::from_fn(|i| self.sizes[self.local(i as u8)]),
                s.trump_suit as u8,
                s.led_suit().map_or(4, |suit| suit as u8),
                &trick,
                0,
                winner,
                best.map_or(40, Card::id),
                [s.points[team], s.points[1 - team]],
                s.trick_index,
                batch,
                depth,
                seed.wrapping_add(offset as u64),
                true,
                None,
            );
            assert!(!results.is_empty(), "No feasible hidden hands");
            for result in results {
                totals[result.card as usize] += result.ev * batch as f64;
            }
            let elapsed = start.elapsed();
            if elapsed + elapsed / (offset as u32 / 4 + 1) >= budget {
                break;
            }
        }
        s.legal_moves()
            .iter()
            .max_by(|a, b| totals[a.id() as usize].total_cmp(&totals[b.id() as usize]))
            .unwrap()
    }
}

fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
    let engine = std::env::args().nth(1).unwrap();
    let mut view = None;
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields[0] {
            "HELLO" => println!("READY {engine}"),
            "NEW" => view = Some(View::new(&fields)),
            "PLAY" => view
                .as_mut()
                .unwrap()
                .play(fields[1].parse().unwrap(), Card::parse(fields[2]).unwrap()),
            "GO" => {
                let v = view.as_ref().unwrap();
                assert_eq!(v.seat, v.state.to_move);
                let legal = v.state.legal_moves();
                let limit = |prefix: &str, default: u32| {
                    fields
                        .iter()
                        .find_map(|x| x.strip_prefix(prefix))
                        .map_or(default, |x| x.parse::<u32>().unwrap().min(default))
                };
                let ms = match fields[1].parse::<u32>().unwrap() {
                    0 => 200,
                    ms => ms.min(200),
                };
                let card = if legal.len() == 1 {
                    legal.lowest().unwrap()
                } else if engine == "kitsune" {
                    let sims = limit("iters=", ms * 320);
                    let worlds = limit("worlds=", 64).min(sims);
                    v.kitsune(worlds as u8, sims / worlds)
                } else if engine == "suecann" {
                    v.suecann(
                        limit("worlds=", limit("iters=", ms)) as usize,
                        limit("depth=", 2) as u8,
                        Duration::from_millis(ms as u64),
                    )
                } else {
                    panic!("Unknown engine {engine}");
                };
                assert!(legal.contains(card));
                println!("MOVE {card}");
            }
            "QUIT" => break,
            "END" => view = None,
            _ => panic!("Unknown command"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_seat_tracks_trump_and_void_suits() {
        let fields = "NEW 1 1 7H 2 3 2C 3C 4C 5C 6C QC JC KC 7C AC"
            .split_whitespace()
            .collect::<Vec<_>>();
        let mut view = View::new(&fields);
        for (seat, card) in [(3, "AD"), (0, "KD"), (1, "2C"), (2, "7H")] {
            view.play(seat, Card::parse(card).unwrap());
        }
        assert_eq!(view.local(2), Player::North.next() as usize);
        assert_eq!(view.state.to_move, 2);
        assert_eq!(view.state.points, [25, 0]);
        assert_eq!(view.sizes, [9; 4]);
        assert_eq!(view.voids, [0, 2, 2, 0]);
        assert!(view.played.contains(view.state.trump_card));
        assert_eq!(view.state.hands.map(CardSet::len), [0, 9, 0, 0]);
    }
}
