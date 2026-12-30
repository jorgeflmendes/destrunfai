use crate::belief::BeliefState;
use crate::nn::SuecaNet;
use crate::search::{DestrunfaiEngine, MoveLimits, SearchParams};
use std::{cell::RefCell, sync::Arc, time::Duration};
use sueca_core::{Card, CardSet};

#[link(wasm_import_module = "env")]
extern "C" {
    fn now_ms() -> f64;
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub struct Instant(f64);

impl Instant {
    pub fn now() -> Self {
        Self(unsafe { now_ms() })
    }
}

impl std::ops::Add<Duration> for Instant {
    type Output = Self;
    fn add(self, duration: Duration) -> Self {
        Self(self.0 + duration.as_secs_f64() * 1000.0)
    }
}

thread_local! {
    static ENGINE: RefCell<DestrunfaiEngine> = RefCell::new({
        let net = SuecaNet::from_bytes(include_bytes!("../weights/destrunfai_human.szw")).unwrap();
        let params = SearchParams { human_aware: true, ..SearchParams::default() };
        DestrunfaiEngine::new(params, Some(Arc::new(net)), 0)
    });
    static HAND: RefCell<Option<BeliefState>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn start_hand(bits: u64, trump: u8, owner: u8, leader: u8) {
    let mut hand = CardSet::EMPTY;
    for id in 0..40 {
        if bits & (1 << id) != 0 {
            hand.insert(Card::from_id(id).unwrap());
        }
    }
    HAND.with(|b| {
        *b.borrow_mut() = Some(BeliefState::new(
            0,
            Card::from_id(trump).unwrap(),
            owner,
            leader,
            hand,
        ))
    });
    ENGINE.with(|e| {
        e.borrow_mut()
            .reseed(0x535A_2026_0001u64.wrapping_add(0x9E37_79B9_7F4A_7C15))
    });
}

#[no_mangle]
pub extern "C" fn observe(seat: u8, card: u8) {
    HAND.with(|b| {
        b.borrow_mut()
            .as_mut()
            .unwrap()
            .observe_play(seat, Card::from_id(card).unwrap())
    });
}

#[no_mangle]
pub extern "C" fn recommend() -> u8 {
    HAND.with(|b| {
        ENGINE.with(|e| {
            e.borrow_mut()
                .search_with_limits(
                    b.borrow().as_ref().unwrap(),
                    MoveLimits {
                        time_ms: 200,
                        ..Default::default()
                    },
                )
                .id()
        })
    })
}
