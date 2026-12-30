const $ = id => document.getElementById(id);
const ranks = ['2', '3', '4', '5', '6', 'Q', 'J', 'K', '7', 'A'];
const suits = ['♣', '♦', '♥', '♠'];
const suitNames = ['clubs', 'diamonds', 'hearts', 'spades'];
let state = null;
let players = ['You', 'Opponent', 'Partner', 'Opponent'];
let busy = false;
let timer = null;
let generation = 0;

function cardLabel(id) {
  return `${ranks[id % 10]} of ${suitNames[Math.floor(id / 10)]}`;
}

const hiddenSeats = ['Left opponent', 'Partner', 'Right opponent'];
const previews = [...$('possibilities').children];
const details = $('card-details');
let inspectedSeat = null;
let possibilities = null;

function cardTag({id, chance}) {
  const tag = document.createElement('span');
  const suit = Math.floor(id / 10);
  tag.className = 'card-tag' + (suit === 1 || suit === 2 ? ' red' : '');
  if (chance === 1) tag.classList.add('certain');
  tag.textContent = ranks[id % 10] + suits[suit];
  tag.title = cardLabel(id);
  return tag;
}

function showDetails(seat) {
  inspectedSeat = seat;
  $('details-title').textContent = hiddenSeats[seat - 1] + ' · Possible cards';
  const groups = new Map();
  for (const card of possibilities[seat]) {
    const percent = card.chance * 100;
    const label = percent === 100 ? 'Certain' : percent < 1 ? '<1%' :
      percent > 99 ? '>99%' : Math.round(percent) + '%';
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(card);
  }
  $('card-groups').replaceChildren(...Array.from(groups, ([label, cards]) => {
    const row = document.createElement('div');
    const heading = document.createElement('strong');
    heading.textContent = label;
    row.append(heading);
    for (let suit = 0; suit < 4; suit++) {
      const suited = cards.filter(c => Math.floor(c.id / 10) === suit);
      if (!suited.length) continue;
      const line = document.createElement('div');
      line.className = 'suit';
      line.append(...suited.map(cardTag));
      row.append(line);
    }
    return row;
  }));
  if (!details.open) details.showModal();
}

previews.forEach((button, i) => {
  button.onclick = () => showDetails(i + 1);
});
details.onclick = event => {
  if (event.target === details) details.close();
};

function renderPossibilities(hand, trump, owner, plays) {
  possibilities = hand && plays.length < 40 ? possibleCards(hand, trump, owner, plays) : null;
  $('possibilities').hidden = !possibilities;
  if (details.open) {
    if (possibilities?.[inspectedSeat].length) showDetails(inspectedSeat);
    else details.close();
  }
  if (!possibilities) return;
  previews.forEach((button, i) => {
    const cards = possibilities[i + 1];
    cards.sort((a, b) => b.chance - a.chance || b.id % 10 - a.id % 10 || a.id - b.id);
    const summary = button.lastElementChild;
    summary.replaceChildren();
    const likely = cards.filter(card => card.chance >= 0.5).slice(0, 3);
    if (likely.length) {
      summary.append(...likely.map(cardTag));
    } else if (cards.length) {
      suits.forEach((symbol, suit) => {
        const icon = document.createElement('span');
        icon.textContent = symbol;
        if (suit === 1 || suit === 2) icon.className = 'red';
        if (!cards.some(card => Math.floor(card.id / 10) === suit)) icon.className = 'absent';
        summary.append(icon);
      });
    } else {
      summary.textContent = 'No cards';
    }
    button.disabled = !cards.length;
    button.setAttribute('aria-label', hiddenSeats[i] + ', ' + cards.length + ' possible cards');
  });
}

function makeCard(id, interactive = false) {
  const suit = Math.floor(id / 10);
  const rank = ranks[id % 10];
  const symbol = suits[suit];
  const element = document.createElement(interactive ? 'button' : 'div');
  element.className = `card${suit === 1 || suit === 2 ? ' red' : ''}`;
  element.setAttribute('aria-label', cardLabel(id));
  if (interactive) {
    element.type = 'button';
    const legal = state.legal.includes(id) && !busy;
    element.disabled = !legal;
    element.classList.toggle('legal', legal);
    element.classList.toggle('waiting', state.phase !== 'play' || state.turn !== 0);
    element.title = legal ? `Play ${cardLabel(id)}` : cardLabel(id);
    element.addEventListener('click', () => move(id));
  }
  const top = document.createElement('span');
  top.className = 'corner';
  top.textContent = rank;
  const small = document.createElement('small');
  small.textContent = symbol;
  top.append(small);
  const bottom = top.cloneNode(true);
  bottom.classList.add('bottom');
  element.append(top, bottom);

  const pipLayouts = {
    2: [[50, 25], [50, 75]],
    3: [[50, 25], [50, 50], [50, 75]],
    4: [[28, 26], [72, 26], [28, 74], [72, 74]],
    5: [[28, 26], [72, 26], [50, 50], [28, 74], [72, 74]],
    6: [[28, 25], [72, 25], [28, 50], [72, 50], [28, 75], [72, 75]],
    7: [[28, 25], [72, 25], [50, 37.5], [28, 50], [72, 50], [28, 75], [72, 75]],
  };
  if (pipLayouts[rank]) {
    for (const [x, y] of pipLayouts[rank]) {
      const pip = document.createElement('span');
      pip.className = 'card-pip';
      pip.style.left = `${x}%`;
      pip.style.top = `${y}%`;
      pip.textContent = symbol;
      element.append(pip);
    }
  } else {
    const pip = document.createElement('span');
    pip.className = 'card-pip large';
    pip.textContent = symbol;
    element.append(pip);
  }
  return element;
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Could not communicate with the engine.');
  return data;
}

function showError(error) {
  renderPossibilities(null);
  $('error').textContent = error.message;
  $('error').hidden = false;
  $('turn-banner').textContent = 'The match was interrupted. Start a new match.';
  $('turn-banner').classList.remove('your-turn');
}

function clearError() {
  $('error').hidden = true;
  $('error').textContent = '';
}

function render() {
  if (!state) return;
  const plays = state.history.flatMap(trick => trick.cards);
  if (state.phase === 'play') plays.push(...state.table);
  renderPossibilities(state.hand, state.trump, state.trumpOwner, plays);
  const humanTurn = state.phase === 'play' && state.turn === 0;
  const last = state.history.at(-1);
  for (let seat = 0; seat < 4; seat++) {
    $(`count-${seat}`).textContent = state.counts[seat];
    const node = $(`seat-${seat}`);
    node.classList.toggle('active', state.phase === 'play' && state.turn === seat);
    if (seat !== 0) {
      $(`name-${seat}`).textContent = players[seat];
      node.querySelector('.card-stack').style.visibility = state.counts[seat] ? 'visible' : 'hidden';
    }
    $(`played-${seat}`).replaceChildren();
  }
  for (const [seat, id] of state.table) {
    const card = makeCard(id);
    if (state.phase === 'trick' && last?.winner === seat) card.classList.add('winning');
    $(`played-${seat}`).append(card);
  }
  $('trump-card').className = '';
  $('trump-card').replaceChildren(makeCard(state.trump));
  $('trump-owner').textContent = state.trumpOwner === 0 ? 'Owner: you' : `Owner: ${players[state.trumpOwner]}`;
  $('hand-number').textContent = state.handNumber;
  $('trick-number').textContent = `Trick ${Math.min(10, state.phase === 'trick' ? state.trick : state.trick + 1)} of 10`;
  $('hand-count').textContent = `${state.hand.length} ${state.hand.length === 1 ? 'card' : 'cards'}`;
  $('match-0').textContent = state.matchPoints[0];
  $('match-1').textContent = state.matchPoints[1];
  $('points-0').textContent = state.points[0];
  $('points-1').textContent = state.points[1];
  $('score-fill').style.width = `${100 * state.points[0] / 120}%`;
  $('score-opponent').style.width = `${100 * state.points[1] / 120}%`;
  const sorted = [...state.hand].sort((a, b) => Math.floor(a / 10) - Math.floor(b / 10) || b % 10 - a % 10);
  $('hand').replaceChildren(...sorted.map(id => makeCard(id, true)));
  if (!sorted.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-hand';
    empty.textContent = 'All cards have been played.';
    $('hand').append(empty);
  }
  $('turn-banner').classList.toggle('your-turn', humanTurn);
  $('continue').hidden = true;
  if (state.phase === 'trick') {
    const winner = last.winner === 0 ? 'You won' : `${players[last.winner]} won`;
    $('turn-banner').textContent = `${winner} the trick · ${last.points} pts`;
  } else if (state.phase === 'hand') {
    $('turn-banner').textContent = state.points[0] === state.points[1] ? 'Hand drawn!' : state.points[0] > state.points[1] ? 'Your team won the hand!' : 'The opponents won the hand.';
    $('continue').textContent = 'Next hand';
    $('continue').hidden = false;
  } else if (state.phase === 'match') {
    $('turn-banner').textContent = state.matchPoints[0] >= 4 ? 'Victory! You won the match.' : 'The opponents won the match.';
    $('continue').textContent = 'Play again';
    $('continue').hidden = false;
  } else {
    $('turn-banner').textContent = humanTurn ? 'Your turn' : `${players[state.turn]} is thinking…`;
  }
  $('continue').disabled = busy;
  $('history-count').textContent = `${state.history.length} / 10`;
  $('history').replaceChildren();
  for (let i = state.history.length - 1; i >= 0; i--) {
    const trick = state.history[i];
    const row = document.createElement('div');
    row.className = 'history-row';
    const index = document.createElement('span');
    index.className = 'history-index';
    index.textContent = `${i + 1}.`;
    const cards = document.createElement('span');
    cards.className = 'history-cards';
    for (const [seat, id] of trick.cards) {
      const item = document.createElement('span');
      const suit = Math.floor(id / 10);
      item.className = suit === 1 || suit === 2 ? 'red' : '';
      item.textContent = ranks[id % 10] + suits[suit];
      item.title = `${players[seat]}: ${cardLabel(id)}`;
      cards.append(item);
    }
    const points = document.createElement('span');
    points.className = `history-points${trick.winner % 2 ? ' other' : ''}`;
    points.textContent = `+${trick.points}`;
    points.title = `Winner: ${players[trick.winner]}`;
    row.append(index, cards, points);
    $('history').append(row);
  }
}

function setBusy(value) {
  busy = value;
  $('start').disabled = value;
  $('continue').disabled = value;
  $('new-game').disabled = value;
}

function schedule() {
  clearTimeout(timer);
  if (!state) return;
  if (state.phase === 'trick' || (state.phase === 'play' && state.turn !== 0)) {
    const run = generation;
    timer = setTimeout(() => { if (run === generation) advance(); }, state.phase === 'trick' ? 1400 : 360);
  }
}

async function command(path, body) {
  if (busy || !state) return;
  clearTimeout(timer);
  setBusy(true);
  render();
  try {
    state = await api(path, { ...body, gameId: state.gameId });
    setBusy(false);
    render();
    schedule();
  } catch (error) {
    setBusy(false);
    showError(error);
    $('hand').querySelectorAll('button').forEach(button => { button.disabled = true; });
  }
}

function move(card) { command('/api/move', { card }); }
function advance() { command('/api/next', {}); }

async function start() {
  if (busy) return;
  clearTimeout(timer);
  generation++;
  setBusy(true);
  clearError();
  const selects = [$('opponent-1'), $('partner'), $('opponent-2')];
  const names = selects.map(select => select.selectedOptions[0]?.textContent || select.value);
  const ids = selects.map(select => select.value);
  $('turn-banner').textContent = 'Dealing cards…';
  $('turn-banner').classList.remove('your-turn');
  $('hand').querySelectorAll('button').forEach(button => { button.disabled = true; });
  try {
    state = await api('/api/start', { agents: ids, timeMs: Number($('budget').value) });
    players = ['You', ...names];
    setBusy(false);
    render();
    schedule();
  } catch (error) {
    state = null;
    setBusy(false);
    showError(error);
  }
}

const staticAdvisor = document.body.hasAttribute('data-static-advisor');
const advisorMode = staticAdvisor || location.pathname === '/advisor' || location.hash === '#advisor';
if (!advisorMode) {
$('setup').addEventListener('submit', event => { event.preventDefault(); start(); });
$('continue').addEventListener('click', () => state?.phase === 'match' ? start() : advance());
$('new-game').addEventListener('click', () => { $('setup').scrollIntoView({ behavior: 'smooth', block: 'center' }); $('partner').focus({ preventScroll: true }); });

(async function init() {
  setBusy(true);
  try {
    const agents = await api('/api/agents');
    for (const id of ['partner', 'opponent-1', 'opponent-2']) {
      const select = $(id);
      for (const agent of agents) {
        const option = document.createElement('option');
        option.value = agent.id;
        option.textContent = agent.id === "destrunfai:human" ? "DestrunfAI Human" : agent.label;
        select.append(option);
      }
      select.value = id === 'partner' ? 'heuristic' : agents.some(agent => agent.id === 'destrunfai') ? 'destrunfai' : 'heuristic';
    }
    setBusy(false);
  } catch (error) {
    showError(error);
  }
})();
}
