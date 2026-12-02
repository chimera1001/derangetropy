#!/usr/bin/env bash
# Runs the four scripts, writes their output to output/, and compares the
# text output with the reference output in expected_output/.
#
# Usage:  bash run_all.sh          (about two minutes)
set -e
set -o pipefail
cd "$(dirname "$0")"
mkdir -p output/figures

python3 constants.py   | tee output/constants.txt
python3 simulations.py | tee output/simulations.txt
python3 checks.py      | tee output/checks.txt
python3 figures.py output/figures | sed '$d'
echo "figures written to output/figures"

echo
for name in constants simulations checks; do
    if cmp -s "output/$name.txt" "expected_output/$name.txt"; then
        echo "$name.txt: identical to the reference output"
    else
        echo "$name.txt: differs from the reference output (see Reproducibility in README.md)"
    fi
done
