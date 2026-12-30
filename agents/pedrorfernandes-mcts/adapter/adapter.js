'use strict';
/**
 * SUECA-P1 adapter for pedrorfernandes/mcts (FEUP 2016 MSc thesis).
 * Supports common uniform search budgets: `GO <time_ms> [iters=N] [worlds=W] [depth=D]`.
 */

const path = require('path');
const readline = require('readline');
const { performance } = require('perf_hooks');

const UPSTREAM = path.resolve(__dirname, '..', 'upstream');
const Sueca = require(path.join(UPSTREAM, 'games', 'sueca'));
const ISMCTS = require(path.join(UPSTREAM, 'search', 'ismcts'));
const DeterminizedUCT = require(path.join(UPSTREAM, 'search', 'determinized-uct'));
const Node = require(path.join(UPSTREAM, 'search', 'node')).Node;
const sample = require(path.join(UPSTREAM, 'utils', 'shuffle')).sample;

const SUIT_TO_UNI = { C: '♣', D: '♦', H: '♥', S: '♠' };
const UNI_TO_SUIT = { '♣': 'C', '♦': 'D', '♥': 'H', '♠': 'S' };

function toUpstreamCard(tok) {
  return tok[0].toUpperCase() + SUIT_TO_UNI[tok[1].toUpperCase()];
}

function toArenaCard(card) {
  return card[0] + UNI_TO_SUIT[card[1]];
}

const mode = (process.argv[2] || 'ismcts').toLowerCase();

function createAlgo(game, player1Based) {
  switch (mode) {
    case 'ismcts-fast':
      return new ISMCTS(game, player1Based, { iterations: 200 });
    case 'ismcts':
      return new ISMCTS(game, player1Based, { iterations: 600 });
    case 'ismcts-scores':
      return new ISMCTS(game, player1Based, {
        iterations: 600,
        enhancements: [{ type: 'reward', name: 'scores-difference' }],
      });
    case 'ismcts-nast':
      return new ISMCTS(game, player1Based, {
        iterations: 600,
        enhancements: [
          { type: 'reward', name: 'scores-difference' },
          { type: 'simulation', name: 'nast' },
        ],
      });
    case 'duct':
      return new DeterminizedUCT(game, player1Based, {
        determinizations: 20,
        iterations: 40,
      });
    default:
      throw new Error('Unknown pedrorfernandes-mcts mode: ' + mode);
  }
}

function parseGoBudgets(parts) {
  const limits = {
    timeMs: parseInt(parts[1] || '0', 10) || 0,
    iters: 0,
    worlds: 0,
    depth: -1,
  };
  for (let i = 2; i < parts.length; i++) {
    const tok = parts[i];
    if (tok.startsWith('iters=')) limits.iters = parseInt(tok.slice(6), 10) || 0;
    else if (tok.startsWith('worlds=')) limits.worlds = parseInt(tok.slice(7), 10) || 0;
    else if (tok.startsWith('depth=')) limits.depth = parseInt(tok.slice(6), 10);
  }
  return limits;
}

function runWithLimits(gameInstance, player1Based, limits) {
  const algo = createAlgo(gameInstance, player1Based);
  const hasCustomBudget = limits.timeMs > 0 || limits.iters > 0 || limits.worlds > 0;
  if (!hasCustomBudget) {
    return algo.selectMove();
  }

  const deadline = limits.timeMs > 0 ? performance.now() + limits.timeMs : Infinity;

  if (mode === 'duct') {
    let maxD = algo.determinizations;
    let itersPerD = algo.iterations;
    if (limits.worlds > 0 && limits.iters > 0) {
      maxD = limits.worlds;
      itersPerD = Math.max(1, Math.floor(limits.iters / limits.worlds));
    } else if (limits.worlds > 0) {
      maxD = limits.worlds;
      itersPerD = algo.iterations;
    } else if (limits.iters > 0) {
      maxD = Math.min(20, limits.iters);
      itersPerD = Math.max(1, Math.floor(limits.iters / maxD));
    } else if (limits.timeMs > 0) {
      // Anytime scaling up or down to fill `timeMs`
      maxD = 5000;
      itersPerD = 40;
    }

    const moveVotes = {};
    const initialNode = new Node({ game: algo.game, depth: 0, mcts: algo });
    let totalRollouts = 0;

    for (let d = 0; d < maxD; d++) {
      if (d >= 1 && performance.now() >= deadline) break;
      if (limits.iters > 0 && totalRollouts >= limits.iters) break;

      const deterministicGame = initialNode.determinize();
      const rootNode = new algo.NodeClass({
        game: deterministicGame,
        depth: 0,
        mcts: algo,
      });

      let ran = 0;
      for (let i = 0; i < itersPerD; i++) {
        if (ran >= 1 && (i & 7) === 0 && performance.now() >= deadline) break;
        if (limits.iters > 0 && totalRollouts >= limits.iters) break;
        const selectedNode = algo.select(rootNode, algo.explorationConstant);
        const endGame = algo.simulate(selectedNode);
        selectedNode.backPropagate(endGame);
        ran++;
        totalRollouts++;
      }

      if (ran > 0) {
        // A deadline can leave some root moves unexpanded. Upstream bestChild assumes a full root.
        const children = rootNode.getChildNodes();
        const bestChild = children.includes(null)
          ? children.filter(Boolean).reduce((a, b) => a.wins / a.visits >= b.wins / b.visits ? a : b)
          : rootNode.bestChild(0);
        if (bestChild) {
          const mv = bestChild.move;
          moveVotes[mv] = (moveVotes[mv] || 0) + 1;
        }
      }
    }

    const entries = Object.entries(moveVotes);
    if (entries.length === 0) {
      return algo.game.getPossibleMoves()[0];
    }
    let maxVotes = -1;
    for (const [, v] of entries) {
      if (v > maxVotes) maxVotes = v;
    }
    const mostVoted = entries.filter(([, v]) => v === maxVotes).map(([m]) => m);
    return mostVoted.length === 1 ? mostVoted[0] : sample(mostVoted, algo.rng);
  }

  // ISMCTS family (`ismcts`, `ismcts-fast`, `ismcts-scores`, `ismcts-nast`)
  algo.rootNode = algo.getInitialRootNode();
  const maxIters = limits.iters > 0 ? limits.iters : (limits.timeMs > 0 ? 100000 : algo.iterations);

  // Optional common world-pool cap (`worlds=W`)
  let worldPool = null;
  if (limits.worlds > 0) {
    worldPool = [];
    const capW = Math.min(limits.worlds, maxIters);
    for (let w = 0; w < capW; w++) {
      if (w >= 1 && performance.now() >= deadline) break;
      worldPool.push(algo.rootNode.determinize());
    }
  }

  for (let i = 0; i < maxIters; i++) {
    if (i >= 1 && (i & 3) === 0 && performance.now() >= deadline) break;
    let node = algo.rootNode;
    const deterministicGame = worldPool
      ? new Sueca(worldPool[i % worldPool.length])
      : node.determinize();
    node = algo.select(node, deterministicGame, algo.explorationConstant);
    node = node.expand(deterministicGame);
    const finishedGame = algo.simulate(deterministicGame, node);
    node.backPropagate(finishedGame);
  }

  const best = algo.rootNode.getMostVisitedChild();
  return best ? best.move : algo.game.getPossibleMoves()[0];
}

let game = null;
let mySeat = 0;

function initGame(seat, trumpCard, trumpOwner, leader, handCards) {
  const g = new Sueca({ seed: 'adapter' });
  g.trumpPlayer = trumpOwner + 1;
  g.nextPlayer = leader + 1;
  g.trumpCard = trumpCard;
  g.trumpSuit = trumpCard[1];
  g.lastTrick = null;
  g.trick = [null, null, null, null];
  g.wonCards = [[], [], [], []];
  g.round = 1;
  g.suitToFollow = null;
  g.hasSuits = [0, 1, 2, 3].map(() => ({ '♠': true, '♥': true, '♦': true, '♣': true }));
  g.winners = null;
  g.error = false;
  g.hands = [0, 1, 2, 3].map((s) => {
    if (s === seat) {
      return handCards.slice();
    }
    const hidden = new Array(10).fill(null);
    if (s === trumpOwner) {
      hidden[0] = trumpCard;
    }
    return hidden;
  });
  return g;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on('line', (raw) => {
  const line = raw.trim();
  if (!line) return;
  const parts = line.split(' ');
  const cmd = parts[0];

  if (cmd === 'HELLO') {
    process.stdout.write(`READY mcts:${mode}\n`);
  } else if (cmd === 'NEW') {
    mySeat = parseInt(parts[2], 10);
    const trumpCard = toUpstreamCard(parts[3]);
    const trumpOwner = parseInt(parts[4], 10);
    const leader = parseInt(parts[5], 10);
    const handCards = parts.slice(6).map(toUpstreamCard);
    game = initGame(mySeat, trumpCard, trumpOwner, leader, handCards);
  } else if (cmd === 'PLAY') {
    const seat = parseInt(parts[1], 10);
    const card = toUpstreamCard(parts[2]);
    if (seat !== mySeat) {
      const hand = game.hands[seat];
      if (hand.indexOf(card) === -1) {
        const nullIdx = hand.indexOf(null);
        if (nullIdx !== -1) {
          hand[nullIdx] = card;
        } else {
          hand.push(card);
        }
      }
    }
    game.move(seat + 1, card);
  } else if (cmd === 'GO') {
    const limits = parseGoBudgets(parts);
    const possible = game.getPossibleMoves();
    let chosen;
    if (possible.length === 1) {
      chosen = possible[0];
    } else {
      try {
        chosen = runWithLimits(game, mySeat + 1, limits);
      } catch (err) {
        try {
          const relaxed = new Sueca(game);
          relaxed.hasSuits = [0, 1, 2, 3].map(() => ({ '♠': true, '♥': true, '♦': true, '♣': true }));
          chosen = runWithLimits(relaxed, mySeat + 1, limits);
        } catch (err2) {
          process.stderr.write(`[mcts:${mode}] fallback after error: ${err2.message}\n`);
          chosen = possible[0];
        }
      }
    }
    process.stdout.write(`MOVE ${toArenaCard(chosen)}\n`);
  } else if (cmd === 'END') {
    game = null;
  } else if (cmd === 'QUIT') {
    rl.close();
    process.exit(0);
  }
});
