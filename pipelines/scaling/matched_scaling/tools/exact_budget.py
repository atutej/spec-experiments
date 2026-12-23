"""How many training tokens D a run gets for a budget of C GPU-hours.

The budget pays for training and for generating the rollouts in the mix:

    C = ct * D  +  cg * T_gen * min(D / M, 1)

ct     training price, GPU-h per token (measured per mix)
cg     generation price, GPU-h per rollout token
T_gen  rollout tokens in the mix,  M  all tokens in the mix

Rollouts are generated once: a run that passes over its mix more than once (D > M) pays the
full generation cost and only training for the repeat passes. Solving for D:

    single pass  (D <= M):  D = C / (ct + cg * T_gen / M)
    otherwise            :  D = (C - cg * T_gen) / ct
"""


def d_exact(C: float, ct: float, cg: float, t_gen: float, m: float):
    """Training tokens D for budget C, and whether the run makes a single pass over its mix."""
    d_single = C / (ct + cg * t_gen / m)
    if d_single <= m:
        return d_single, "single-pass"
    return (C - cg * t_gen) / ct, "multi-pass"
