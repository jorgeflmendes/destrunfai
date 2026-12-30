const ranks = '23456QJK7A';
const deck = [...'CDHS'].flatMap(suit => [...ranks].map(rank => rank + suit));
const points = [0, 0, 0, 0, 0, 2, 3, 4, 10, 11];
let engine;

async function advise({hand, trump, owner, leader, plays}) {
  if (hand.length !== 10 || new Set(hand).size !== 10 || hand.some(c => !deck.includes(c)) ||
      !deck.includes(trump) || hand.includes(trump) !== (owner === 0)) {
    throw Error('Check your ten cards, the exposed trump and its owner.');
  }
  if (!engine) {
    const response = await fetch('destrunfai-human.wasm', {cache: 'no-cache'});
    if (!response.ok) throw Error('The Human model is missing. Run python3 scripts/export_web.py.');
    const {instance} = await WebAssembly.instantiate(await response.arrayBuffer(), {
      env: {now_ms: () => performance.now()},
    });
    engine = instance.exports;
  }
  const mask = hand.reduce((bits, c) => bits | (1n << BigInt(deck.indexOf(c))), 0n);
  engine.start_hand(mask, deck.indexOf(trump), owner, leader);
  const seen = new Set(), score = [0, 0], voids = Array.from({length: 4}, () => new Map());
  let turn = leader, trick = [];
  for (let i = 0; i <= plays.length; i++) {
    const lastCardIsTrump = i >= 36 && turn === owner && !seen.has(trump);
    const available = deck.filter(c => !seen.has(c) && hand.includes(c) === (turn === 0) &&
      (c !== trump || turn === owner) && (!lastCardIsTrump || c === trump));
    let legal = available.filter(c => !voids[turn].has(c[1]));
    const suit = trick[0]?.[1][1];
    const follows = legal.filter(c => c[1] === suit);
    if ((turn === 0 && follows.length) || (turn === owner && follows.includes(trump))) legal = follows;
    if (i === plays.length) {
      let move = null;
      if (turn === 0 && i < 40) {
        move = deck[engine.recommend()];
        if (!legal.includes(move)) throw Error('The Human model returned an invalid card.');
      }
      return {turn, legal, available, move, score, trick};
    }
    const card = plays[i];
    if (!available.includes(card)) throw Error('That card conflicts with the recorded hand.');
    if (!legal.includes(card)) {
      const earlier = voids[turn].get(card[1]);
      return {turn, legal: [], available: [], move: null, score, trick: [...trick, [turn, card]],
        revoke: {seat: turn, trick: earlier ?? Math.floor(i / 4) + 1, suit: earlier ? card[1] : suit, evidence: card}};
    }
    if (suit && suit !== card[1] && !voids[turn].has(suit)) voids[turn].set(suit, Math.floor(i / 4) + 1);
    engine.observe(turn, deck.indexOf(card));
    seen.add(card);
    trick.push([turn, card]);
    turn = (turn + 1) % 4;
    if (trick.length === 4) {
      const strength = c => ranks.indexOf(c[0]) + (c[1] === trump[1] ? 20 : c[1] === suit ? 10 : 0);
      [turn] = trick.reduce((winner, play) => strength(play[1]) > strength(winner[1]) ? play : winner);
      score[turn % 2] += trick.reduce((sum, [, c]) => sum + points[ranks.indexOf(c[0])], 0);
      trick = [];
    }
  }
}

self.onmessage = async ({data}) => {
  try {
    self.postMessage(await advise(data));
  } catch (error) {
    self.postMessage({error: error.message});
  }
};
