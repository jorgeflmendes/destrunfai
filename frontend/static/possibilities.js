// Count equally likely deals consistent with the public plays. Cards with the
// same eligible seats are interchangeable, so count once per eligibility mask.
function possibleCards(hand, trump, owner, plays) {
  const known = new Set(hand);
  const remaining = [10, 10, 10, 10];
  const allowed = [14, 14, 14, 14]; // Bits 1, 2 and 3 are the hidden seats.
  for (let i = 0; i < plays.length; i++) {
    const [seat, id] = plays[i];
    known.add(id);
    remaining[seat]--;
    const lead = Math.floor(plays[i - i % 4][1] / 10);
    if (Math.floor(id / 10) !== lead) allowed[lead] &= ~(1 << seat);
  }

  const groups = new Map();
  for (let id = 0; id < 40; id++) {
    if (known.has(id)) continue;
    let mask = allowed[Math.floor(id / 10)];
    if (id === trump) mask &= 1 << owner;
    if (!groups.has(mask)) groups.set(mask, []);
    groups.get(mask).push(id);
  }

  const result = [[], [], [], []];
  for (const [mask, cards] of groups) {
    const rest = [];
    for (const [other, ids] of groups) {
      for (const id of ids) if (id !== cards[0]) rest.push(other);
    }
    // At most 30! / (10!)^3 deals, within the exact integer range of Number.
    const memo = new Map();
    function count(left, partner, right) {
      if (left < 0 || partner < 0 || right < 0) return 0;
      const n = left + partner + right;
      if (!n) return 1;
      const key = (n * 11 + left) * 11 + partner;
      if (memo.has(key)) return memo.get(key);
      const seats = rest[n - 1];
      let total = 0;
      if (seats & 2) total += count(left - 1, partner, right);
      if (seats & 4) total += count(left, partner - 1, right);
      if (seats & 8) total += count(left, partner, right - 1);
      memo.set(key, total);
      return total;
    }
    const ways = remaining.map((_, seat) => {
      if (!(mask & (1 << seat))) return 0;
      return count(remaining[1] - (seat === 1), remaining[2] - (seat === 2), remaining[3] - (seat === 3));
    });
    const total = ways[1] + ways[2] + ways[3];
    if (!total) return null;
    for (let seat = 1; seat <= 3; seat++) {
      if (!ways[seat]) continue;
      for (const id of cards) result[seat].push({id, chance: ways[seat] / total});
    }
  }
  return result;
}

if (typeof module !== 'undefined') module.exports = {possibleCards};
