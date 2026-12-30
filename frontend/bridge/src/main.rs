use std::io::{self, BufRead, Write};
use std::path::Path;

use sueca_arena::registry::AgentRegistry;
use sueca_core::{Card, Deal, FastRng, GameState, TrickResult};
use sueca_protocol::{Agent, SearchBudget};

struct Game {
    agents: Vec<Box<dyn Agent>>,
    rng: FastRng,
    state: GameState,
    hand: u64,
    match_points: [u8; 2],
    table: Vec<[u8; 2]>,
    history: Vec<(Vec<[u8; 2]>, TrickResult)>,
    phase: &'static str,
    budget: SearchBudget,
}

impl Game {
    fn new(agents: Vec<Box<dyn Agent>>, seed: u64, time_ms: u64) -> Result<Self, String> {
        let mut rng = FastRng::new(seed);
        let deal = Deal::random(&mut rng, 0);
        let mut game = Self {
            agents,
            rng,
            state: GameState::from_deal(&deal),
            hand: 1,
            match_points: [0; 2],
            table: Vec::new(),
            history: Vec::new(),
            phase: "play",
            budget: SearchBudget {
                time_ms,
                ..SearchBudget::default()
            },
        };
        game.begin(deal)?;
        Ok(game)
    }

    fn begin(&mut self, deal: Deal) -> Result<(), String> {
        self.state = GameState::from_deal(&deal);
        self.table.clear();
        self.history.clear();
        self.phase = "play";
        for (i, agent) in self.agents.iter_mut().enumerate() {
            let seat = (i + 1) as u8;
            agent.new_game(
                self.hand,
                seat,
                deal.trump_card,
                deal.trump_owner,
                deal.first_leader,
                deal.hands[seat as usize],
            )?;
        }
        Ok(())
    }

    fn play(&mut self, card: Card) -> Result<(), String> {
        let seat = self.state.to_move;
        let result = self.state.play(card)?;
        self.table.push([seat, card.id()]);
        for agent in &mut self.agents {
            agent.on_play(seat, card)?;
        }
        if let Some(trick) = result {
            self.history.push((self.table.clone(), trick));
            self.phase = "trick";
        }
        if let Some(outcome) = self.state.outcome() {
            for i in 0..2 {
                self.match_points[i] += outcome.match_points[i];
            }
            for agent in &mut self.agents {
                agent.on_game_end(
                    outcome.card_points[0],
                    outcome.card_points[1],
                    outcome.match_points[0],
                    outcome.match_points[1],
                )?;
            }
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<(), String> {
        match self.phase {
            "trick" => {
                self.table.clear();
                self.phase = if !self.state.is_finished() {
                    "play"
                } else if self.match_points.iter().any(|&p| p >= 4) {
                    "match"
                } else {
                    "hand"
                };
            }
            "hand" => {
                self.hand += 1;
                let deal = Deal::random(&mut self.rng, ((self.hand - 1) % 4) as u8);
                self.begin(deal)?;
            }
            "play" if self.state.to_move != 0 => {
                let card = self.agents[self.state.to_move as usize - 1].choose_move(self.budget)?;
                self.play(card)?;
            }
            _ => return Err("Cannot advance at this point".into()),
        }
        Ok(())
    }

    fn snapshot(&self) {
        let hand: Vec<u8> = self.state.hands[0].iter().map(Card::id).collect();
        let legal: Vec<u8> = if self.phase == "play" && self.state.to_move == 0 {
            self.state.legal_moves().iter().map(Card::id).collect()
        } else {
            Vec::new()
        };
        let counts = self.state.hands.map(|hand| hand.len());
        let history: Vec<String> = self
            .history
            .iter()
            .map(|(cards, result)| {
                format!(
                    r#"{{"cards":{:?},"winner":{},"points":{}}}"#,
                    cards, result.winner, result.points
                )
            })
            .collect();
        // Only the human player's hand and public observations leave the engine.
        println!(
            r#"{{"hand":{:?},"legal":{:?},"counts":{:?},"table":{:?},"history":[{}],"trump":{},"trumpOwner":{},"turn":{},"trick":{},"handNumber":{},"points":{:?},"matchPoints":{:?},"phase":"{}"}}"#,
            hand,
            legal,
            counts,
            self.table,
            history.join(","),
            self.state.trump_card.id(),
            self.state.trump_owner,
            self.state.to_move,
            self.state.trick_index,
            self.hand,
            self.state.points,
            self.match_points,
            self.phase
        );
        let _ = io::stdout().flush();
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 5 {
        return Err("Expected three agent IDs, seed and time budget".into());
    }
    let registry = AgentRegistry::load(Path::new("agents/registry.toml"))?;
    let seed: u64 = args[3].parse().map_err(|_| "Invalid seed")?;
    let time_ms = args[4].parse().map_err(|_| "Invalid budget")?;
    let mut agents = Vec::new();
    for (i, id) in args[..3].iter().enumerate() {
        if id != "random"
            && id != "heuristic"
            && !registry
                .entries
                .get(id)
                .is_some_and(|entry| !entry.command.is_empty() && entry.status == "ready")
        {
            return Err(format!("Unavailable agent: {id}"));
        }
        agents.push(registry.spawn_agent(id, seed.wrapping_add(i as u64 + 1))?);
    }
    let mut game = Game::new(agents, seed, time_ms)?;
    game.snapshot();
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line == "QUIT" {
            break;
        }
        if line == "NEXT" {
            game.advance()?;
        } else if let Some(token) = line.strip_prefix("PLAY ") {
            let card = token.parse::<u8>().ok().and_then(Card::from_id);
            if let Some(card) = card.filter(|&c| {
                game.phase == "play"
                    && game.state.to_move == 0
                    && game.state.legal_moves().contains(c)
            }) {
                game.play(card)?;
            } else {
                println!("ERR Illegal move");
                let _ = io::stdout().flush();
                continue;
            }
        } else {
            println!("ERR Unknown command");
            let _ = io::stdout().flush();
            continue;
        }
        game.snapshot();
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        println!("ERR {}", error.replace(['\n', '\r'], " "));
        let _ = io::stdout().flush();
        std::process::exit(1);
    }
}
