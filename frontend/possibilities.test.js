const test = require('node:test');
const assert = require('node:assert/strict');
const {possibleCards} = require('./static/possibilities.js');

const hand = [0, 1, 2, 3, 10, 11, 12, 20, 21, 30];

test('the exposed trump takes one place in its owner’s hand', () => {
  const cards = possibleCards(hand, 29, 2, []);
  assert.equal(cards[2].find(c => c.id === 29).chance, 1);
  assert.equal(cards[2].find(c => c.id === 39).chance, 9 / 29);
  assert.equal(cards[1].find(c => c.id === 39).chance, 10 / 29);
  assert.ok(cards[1].every(c => c.id !== 29 && !hand.includes(c.id)));
});

test('two players missing clubs force every unseen club into the third hand', () => {
  const plays = [[0, 0], [1, 19], [2, 29]];
  const cards = possibleCards(hand.slice(1), 29, 2, plays);
  assert.ok(cards[1].every(c => c.id >= 10));
  assert.ok(cards[2].every(c => c.id >= 10));
  assert.equal(cards[3].filter(c => c.id < 10 && c.chance === 1).length, 6);
  for (const seat of [1, 2, 3]) {
    assert.ok(cards[seat].every(c => !plays.some(([, id]) => id === c.id)));
    const expected = cards[seat].reduce((sum, c) => sum + c.chance, 0);
    assert.ok(Math.abs(expected - (seat === 3 ? 10 : 9)) < 1e-10);
  }
});
