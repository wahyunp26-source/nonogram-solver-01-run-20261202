# Nonogram Solver

A nonogram solver for 10-puzzle sets up to 70×70, in a single `main.ts` (Node 22, standard library only, no network, fully deterministic).

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/wahyunp26-source/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/wahyunp26-source/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it works

- **Exact line solving** by forward/backward DP over block placements (O(n·k) per line): a cell is fixed when every consistent placement agrees on it. Two forward states (clean cut vs. block ending exactly at the cut) make the solve exact.
- **Propagation to a fixed point** over dirty rows/columns only (incremental), with all scratch buffers reused.
- **Full probing at the root** (lookahead-1 over every unknown cell): each cell is tried filled and empty; a contradiction adopts the surviving trial's whole grid, and cells both trials agree on are fixed (consensus).
- **Depth-first search** (explicit stack, never recursion) on single cells: branch on the unknown cell of the most constrained line whose fill fraction is closest to a half, majority value first. Fill fractions come from a capped counting DP.
- **Deterministic work budgets** (line-solve counts, never wall time) bound probing and search, so two runs write identical bytes. A puzzle that runs out of budget is still answered with a validly formatted grid.

## Local run

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Practice set (kit): **600,000** (6/10 solved) vs the house baseline line-guess 1.0.0 at **200,000** (2/10), in ~22 s locally for the whole set — well inside the 60 s wall budget.
