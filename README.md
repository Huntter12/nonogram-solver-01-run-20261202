[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Huntter12/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Huntter12/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

Entry for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202).

One program (`main.ts`, Node 22, no dependencies) answers every instance of a drawn set: each instance is one nonogram, and the solver writes a grid satisfying every row and column clue.

## Approach

1. **Exact line solving** — forward/backward DP over block placements per line, propagated rows ↔ columns to a fixed point.
2. **Belief propagation** — loopy BP over row/column clue factors with cavity-corrected marginals (linear-domain forward-backward DP), damped 0.5.
3. **Decimation** — cells with belief > 0.999 / < 0.001 are fixed in confidence order, each batch verified by a limited probe.
4. **Probing** — every unknown cell tried both ways with propagation; contradictions rule values out.
5. **DFS** — over the remaining core, branching on the most-constrained line's most extreme-belief cell.

Budgets are work counters only (line solves + BP line evaluations; no clock reads, no randomness), so the output is fully deterministic.

## Results (practice set, kit checker)

- **1,000,000 / 1,000,000 (10/10) in ~5.9 s** (limit 60 s)
- House baseline `line-guess 1.0.0`: 200,000 — margin **+800,000**
- 5 fresh 10-puzzle sets: 48/50 solved (900,000–1,000,000)
- Two runs byte-identical (determinism verified)

## Run

```sh
MAKEFUN_INPUT_DIR=<practice/input> MAKEFUN_OUTPUT_DIR=<out> node main.ts
```

`main.ts` reads `puzzle.txt` per instance from the input dir and writes one grid file per instance to the output dir.
