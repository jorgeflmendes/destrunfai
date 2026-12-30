#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

cargo build --quiet --release -p sueca-arena -p destrunfai
if [ "${1-}" = --list ]; then
    shift
    exec ./target/release/sueca-arena list "$@"
fi
exec ./target/release/sueca-arena match "$@"
