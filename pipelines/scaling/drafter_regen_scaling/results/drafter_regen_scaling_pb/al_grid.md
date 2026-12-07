# Acceptance length of the grid cells (f = 1: the full 281,000-prompt pool)

Mean over the nine Marin-policy tasks of the mean over two seeds. A dash: the cell's evaluation is incomplete. Written by `tools/make_grid.py`; nothing is fitted.

| C (two-node hours) | rho = 0 | rho = 0.25 | rho = 0.5 | rho = 1 |
|---:|---:|---:|---:|---:|
| 3 | 2.627 | 3.147 | 3.138 | 2.568 |
| 6 | 2.654 | 3.293 | 3.394 | 3.000 |
| 12 | - | 3.342 | 3.525 | 3.344 |

## Cells

| cell | D (B tokens) | epochs | AL | seed spread | results |
|---|---:|---:|---:|---:|---:|
| C03_rho000_f100 | 1.14 | 5.91 | 2.627 | 0.094 | 18/18 |
| C03_rho025_f100 | 1.01 | 4.00 | 3.147 | 0.050 | 18/18 |
| C03_rho050_f100 | 0.75 | 2.09 | 3.138 | 0.069 | 18/18 |
| C03_rho100_f100 | 0.36 | 0.13 | 2.568 | 0.023 | 18/18 |
| C06_rho000_f100 | 2.28 | 11.81 | 2.654 | 0.037 | 18/18 |
| C06_rho025_f100 | 2.15 | 8.52 | 3.293 | 0.044 | 18/18 |
| C06_rho050_f100 | 1.89 | 5.24 | 3.394 | 0.103 | 18/18 |
| C06_rho100_f100 | 0.73 | 0.25 | 3.000 | 0.056 | 18/18 |
| C12_rho000_f100 | 4.56 | 23.62 | - | - | 15/18 |
| C12_rho025_f100 | 4.43 | 17.58 | 3.342 | 0.064 | 18/18 |
| C12_rho050_f100 | 4.17 | 11.54 | 3.525 | 0.095 | 18/18 |
| C12_rho100_f100 | 1.46 | 0.51 | 3.344 | 0.052 | 18/18 |
