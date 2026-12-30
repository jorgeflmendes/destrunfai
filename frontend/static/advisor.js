if (advisorMode) {
document.body.classList.add('advisor');
$('setup').closest('section').hidden = true;
$('advisor-panel').hidden = $('advisor-entry').hidden = false;
$('mode').href = location.hash ? '/?mode=simulator' : '/';
$('mode').hidden = staticAdvisor;
$('mode').textContent = 'Simulator';
$('new-game').textContent = 'New hand';
document.querySelectorAll('.match-score').forEach(node => node.hidden = true);
const log = [];
const el = id => document.getElementById(id);
const seats = ['You', ...hiddenSeats];
const symbols = {C:'♣', D:'♦', H:'♥', S:'♠'};
const deck = Object.keys(symbols).flatMap(s => [...'23456QJK7A'].map(r => r+s));
const label = c => c[0] + symbols[c[1]];
const hand = new Set();
let plays = [], state = null, busy = false;
deck.forEach(c => {
  const option = new Option(label(c), c);
  option.className = 'DH'.includes(c[1]) ? 'red' : '';
  el('trump').add(option);
});
seats.forEach((s,i) => el('owner').add(new Option(s,i)));

seats.forEach((s,i) => el('leader').add(new Option(s,i)));
function groupBySuit(container, cards, makeButton) {
  const groups = [];
  for (const [suit, symbol] of Object.entries(symbols)) {
    const suited = deck.filter(c => c[1] === suit && cards.includes(c)).reverse();
    if (!suited.length) continue;
    const row = document.createElement('div');
    row.className = 'suit-row';
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', suitNames[Math.floor(deck.indexOf(suited[0]) / 10)]);
    const icon = document.createElement('strong');
    icon.className = suit === 'D' || suit === 'H' ? 'red' : '';
    icon.textContent = symbol;
    row.append(icon, ...suited.map(makeButton));
    groups.push(row);
  }
  container.classList.add('suit-groups');
  container.replaceChildren(...groups);
}

function render() {
  const done = plays.length === 40;
  document.body.classList.toggle('choosing-hand', !state);
  el('advisor-setup').hidden = el('advisor-start').hidden = !!state;
  el('undo').hidden = !state;
  el('advisor-panel').hidden = !!state;
  el('undo').disabled = busy || !plays.length;
  el('new-game').disabled = busy;
  el('advisor-start').disabled = busy || hand.size !== 10;
  const message = !state ? 'Select your hand (' + hand.size + '/10)' :
    state.revoke ? 'Revoke: ' + seats[state.revoke.seat] + ' failed to follow ' +
      symbols[state.revoke.suit] + ' in trick ' + state.revoke.trick + ' (recorded ' + label(state.revoke.evidence) + ')' :
    done ? 'Hand complete' : state.turn === 0 ? 'Your turn · Recommended: ' + label(state.move) :
    seats[state.turn] + ' · Select card';
  el('status').replaceChildren(...message.split(/([A7KJQ65432]?[♦♥])/u).map(part => {
    if (!/[♦♥]/u.test(part)) return part;
    const span = document.createElement('span');
    span.className = 'red';
    span.textContent = part;
    return span;
  }));
  el('trump').classList.toggle('red', 'DH'.includes(el('trump').value[1]));
  el('hand').hidden = !state;
  el('hand').classList.toggle('your-turn', state?.turn === 0 && !done && !state.revoke);
  el('trump-card').classList.remove('trump-placeholder');
  el('hand').previousElementSibling.hidden = !state;
  el('trump-card').replaceChildren(makeCard(deck.indexOf(el('trump').value)));
  el('trump-owner').textContent = 'Owner: ' + seats[el('owner').value];
  el('trick-number').textContent = 'Trick ' + Math.min(10, Math.floor((plays.length - Number(!!state?.revoke))/4)+1) + ' of 10';
  seats.forEach((name, seat) => {
    el('seat-'+seat).classList.toggle('active', !!state && !done && !state.revoke && state.turn === seat);
    el('played-'+seat).replaceChildren();
    el('count-'+seat).textContent = state ? 10-log.filter(p => p.seat === seat).length : seat === 0 ? hand.size : 10;
  });
  for (const [seat,c] of state?.trick || []) el('played-'+seat).append(makeCard(deck.indexOf(c)));
  (state?.score || [0,0]).forEach((v,i) => {
    el('points-'+i).textContent = v;
    el(i ? 'score-opponent' : 'score-fill').style.width = v/1.2 + '%';
  });
  el('history-count').textContent = Math.floor((plays.length - Number(!!state?.revoke))/4) + ' / 10';
  el('history').replaceChildren();
  for (let i=4; i<=plays.length - Number(!!state?.revoke); i+=4) {
    const row = document.createElement('div');
    row.className = 'history-row';
    const cards = document.createElement('span');
    cards.className = 'history-cards';
    for (const c of plays.slice(i-4,i)) {
      const item = document.createElement('span');
      item.className = 'DH'.includes(c[1]) ? 'red' : '';
      item.textContent = label(c);
      cards.append(item);
    }
    row.append((i/4) + '.', cards, seats[log[i-1].winner]);
    el('history').prepend(row);
  }
  function cardButton(c) {
    const b = document.createElement('button');
    b.className = 'card-choice';
    b.setAttribute('aria-label', cardLabel(deck.indexOf(c)));
    b.disabled = busy || (!state && (c === el('trump').value || (hand.size === 10 && !hand.has(c))));
    b.setAttribute('aria-pressed', String(state ? c === state.move : hand.has(c)));
    b.onclick = () => {
      if (state) return update([...plays,c]);
      el('advisor-error').textContent = '';
      if (hand.has(c)) hand.delete(c); else hand.add(c);
      render();
    };
    return b;
  }
  const own = [...hand].filter(c => !plays.includes(c));
  renderPossibilities(state && !state.revoke ? own.map(c => deck.indexOf(c)) : null,
    deck.indexOf(el('trump').value), Number(el('owner').value),
    log.map((play, i) => [play.seat, deck.indexOf(plays[i])]));
  el('hand-count').textContent = own.length + (own.length === 1 ? ' card' : ' cards');
  const sorted = Object.keys(symbols).flatMap(s => deck.filter(c => c[1] === s && own.includes(c)).reverse());
  el('hand').replaceChildren(...sorted.map(c => {
    const b = cardButton(c);
    b.append(makeCard(deck.indexOf(c)));
    b.disabled = busy || (state && (state.turn !== 0 || !state.legal.includes(c)));
    return b;
  }));
  groupBySuit(el('picker'), !state ? deck : !done && state.turn !== 0 ? state.available : [], c => {
    const button = cardButton(c);
    button.textContent = label(c);
    button.classList.toggle('red', 'DH'.includes(c[1]));
    return button;
  });
}
let worker;
async function update(next) {
  if (busy) return;
  busy = true;
  render();
  el('advisor-error').textContent = '';
  el('leader').disabled = el('trump').disabled = el('owner').disabled = true;
  try {
    worker ??= new Worker('./advisor-worker.js');
    const result = await new Promise((resolve, reject) => {
      worker.onmessage = ({data}) => data.error ? reject(Error(data.error)) : resolve(data);
      worker.onerror = () => {
        worker.terminate();
        worker = null;
        reject(Error('Could not start the Human model worker.'));
      };
      const owner = Number(el('owner').value);
      worker.postMessage({hand: [...hand], trump: el('trump').value, owner,
        leader: el('leader').value === '' ? (owner + 1) % 4 : Number(el('leader').value), plays: next});
    });
    if (next.length > plays.length) log.push({seat:state.turn,winner:result.turn});
    if (next.length < plays.length) log.pop();
    state = result;
    plays = next;
  } catch (error) { el('advisor-error').textContent = error.message; }
  busy = false;
  el('leader').disabled = el('trump').disabled = el('owner').disabled = !!state;
  render();
}
el('advisor-setup').onsubmit = event => { event.preventDefault(); update([]); };
el('undo').onclick = () => update(plays.slice(0,-1));
let assignedTrump = el('trump').value;
let trumpOwner = el('owner').value;
if (trumpOwner === '0') hand.add(assignedTrump);

function changeTrump() {
  const card = el('trump').value;
  const owner = el('owner').value;
  if (owner === '0' && trumpOwner !== '0' && hand.size === 10 && !hand.has(card)) {
    el('owner').value = trumpOwner;
    el('trump').value = assignedTrump;
    el('advisor-error').textContent = 'Remove one card to make room for the exposed trump.';
    return;
  }
  if (trumpOwner === '0') hand.delete(assignedTrump);
  if (owner === '0') hand.add(card);
  else hand.delete(card);
  assignedTrump = card;
  trumpOwner = owner;
  el('advisor-error').textContent = '';
  render();
}
el('owner').onchange = el('trump').onchange = changeTrump;
el('new-game').onclick = () => location.reload();
render();

}
