#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

cargo build --quiet --release -p sueca-arena -p destrunfai
wizard=--wizard
for arg do
    case "$arg" in
        --seat|--partner|--opp|--opp1|--opp2|--p[0-3]|--wizard) wizard=; break ;;
    esac
done
exec ./target/release/sueca-arena play $wizard "$@"
