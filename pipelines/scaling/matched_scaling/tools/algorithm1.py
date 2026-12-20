"""Algorithm 1 of the paper: the cost-share-matched mix.

    select(orig_len, tg_len, order, s_star)  ->  is_rollout (bool per prompt), T_gen, T_orig

Lengths are the total tokens of a row (prompt included), as in L0 and L1 of the paper's Table 1. `order` is the fixed random order in which the prompts are scanned.
A prompt takes its rollout whenever the rollout token share so far is below the target s_star, and its original completion otherwise; s_star = 1 takes every rollout
(the share reaches 1 after the first prompt and would otherwise admit one original row).
"""

import numpy as np


def target_token_share(alpha: float, ct: float, cg: float) -> float:
    """s*(alpha) = alpha ct / (alpha ct + (1 - alpha)(cg + ct)): the rollout token share whose cost share is alpha."""
    return alpha * ct / (alpha * ct + (1.0 - alpha) * (cg + ct))


def cost_share(t_gen: float, t_orig: float, ct: float, cg: float) -> float:
    gen = (cg + ct) * t_gen
    return gen / (gen + ct * t_orig) if gen + t_orig else 0.0


def select(orig_len, tg_len, order, s_star: float):
    orig, tg = np.asarray(orig_len).tolist(), np.asarray(tg_len).tolist()
    is_rollout = np.zeros(len(orig), dtype=bool)
    t_gen = t_orig = 0
    for i in np.asarray(order).tolist():
        if s_star == 1.0 or t_gen < s_star * max(t_gen + t_orig, 1):        # share so far < target
            is_rollout[i] = True
            t_gen += tg[i]
        else:
            t_orig += orig[i]
    return is_rollout, t_gen, t_orig


if __name__ == "__main__":                                                  # self-test on synthetic lengths
    rng = np.random.default_rng(0)
    n = 200_000
    o, g = rng.integers(50, 4000, n), rng.integers(200, 9000, n)
    order = rng.permutation(n)
    for s in (0.0, 0.1, 0.3, 0.7, 1.0):
        r, tg_, to_ = select(o, g, order, s)
        share = tg_ / (tg_ + to_)
        assert abs(share - s) < 1e-3, (s, share)
        assert tg_ == g[r].sum() and to_ == o[~r].sum()
        assert (s != 1.0 or r.all()) and (s != 0.0 or not r.any())
        print(f"s*={s:.2f}: realized {share:.4f}, rollout rows {r.sum():,}/{n:,}")
    print("ok")
