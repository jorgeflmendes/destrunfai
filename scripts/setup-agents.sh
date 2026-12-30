#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

clone_agent() {
    dest="agents/$2/upstream"
    if [ ! -d "$dest" ]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "https://github.com/$1.git"
        git -C "$dest" fetch --depth 1 origin "$3"
        git -C "$dest" checkout -q --detach FETCH_HEAD
    elif [ "$(git -C "$dest" rev-parse HEAD)" != "$3" ]; then
        echo "$dest does not match the benchmark revision $3" >&2
        exit 1
    fi
}

clone_agent GAIPS/sueca-solver gaips cec068db96260522b7be63cbec16c1c0d13b4d1d
clone_agent GuilhermeLeitao2002/Game-of-Sueca-Engine game-of-sueca-engine 777f0c1ee4e607577cb90cf5886c73e3c4322f9d
clone_agent alxmra/relesu relesu d3fe91314e26c78f1d3d3858a9e602059ee55643
clone_agent pedrorfernandes/mcts pedrorfernandes-mcts 68ea2f5edf54920e1a5205df3a76dbac8852fc50
clone_agent dlopes0/freesueca freesueca 1b24dad700fbd3254619f70f3c5f297bc2098c64
clone_agent KitsuneX7/Sueca-engine kitsune cc77f3de1b12ab10b5184a147a4b5d910c048008
clone_agent Mycsina/suecann suecann a1839594d8cfea96310df0989865ca3e4fe5a36f

cargo build --locked --release --manifest-path agents/pimc/Cargo.toml --target-dir target

if command -v c++ >/dev/null; then
    (
        cd agents/freesueca
        mkdir -p bin
        c++ -std=c++20 -O3 -Iupstream/include adapter/main.cpp \
            upstream/src/card.cpp upstream/src/trick.cpp upstream/src/scoring.cpp \
            upstream/src/hidden_hand_sampler.cpp upstream/src/void_tracker.cpp \
            upstream/src/hand_simulator.cpp upstream/src/monte_carlo_strategy.cpp \
            upstream/src/deck.cpp upstream/src/greedy_strategy.cpp \
            upstream/src/card_tracker.cpp upstream/src/risk_assessment.cpp -o bin/freesueca
    )
else
    echo "Skipping FreeSueca. Install a C++20 compiler." >&2
fi

if command -v mcs >/dev/null && command -v mono >/dev/null; then
    mkdir -p agents/gaips/bin
    cp agents/gaips/upstream/Microsoft.Solver.Foundation.dll agents/gaips/bin/
    mcs -optimize+ -r:System.Data.Linq -r:System.ServiceModel -out:agents/gaips/bin/gaips-agent \
        -r:agents/gaips/bin/Microsoft.Solver.Foundation.dll \
        agents/gaips/upstream/shared-files/*.cs agents/gaips/adapter/GaipsAdapter.cs
else
    echo "Skipping GAIPS. Install mono-devel to build it." >&2
fi

if command -v npm >/dev/null; then
    npm ci --prefix agents/pedrorfernandes-mcts
else
    echo "Skipping MCTS dependencies. Install Node.js and npm." >&2
fi
