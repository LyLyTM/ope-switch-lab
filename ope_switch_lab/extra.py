"""Extra constructions: target-only counterexample, baselines, bounds."""
from fractions import Fraction as F
import math
import random
from .core import (MDP, q_values, occupancy, sample_trajectory,
                   _solve_float)


def target_only_counterexample():
    """q^b and q^e linear in d=2 features at every stage, but some
    replacement policy's q is not (cf. paper Sec. E.6 remark).
    H=2, root actions 1..3 -> branches; branch rewards (0,1,1/2),
    logger (1/2,1/2,0), target picks action 2: v^b=v^e=1/2 at every
    branch, yet lambda=(1,0) on branch 1 gives v=3/4 there.
    phi0 rows (1,t), t=0,1,2 (action 0 also -> branch 1, t=0):
    span = affine sequences; (3/4,1/2,1/2) is not affine."""
    branches = [1, 2, 3]
    states = [[0], branches, [99]]
    actions = [0, 1, 2, 3]
    P, r, phi = [{}, {}], [{}, {}], [{}, {}]
    rew = {0: F(0), 1: F(1), 2: F(1, 2), 3: F(1, 2)}
    for a in actions:
        tgt = a if a in branches else 1
        P[0][(0, a)] = {tgt: F(1)}
        r[0][(0, a)] = F(0)
        phi[0][(0, a)] = (F(1), F(tgt - 1))
    for s in branches:
        for a in actions:
            P[1][(s, a)] = {99: F(1)}
            r[1][(s, a)] = rew[a]
            phi[1][(s, a)] = (rew[a], F(1))
    mdp = MDP(states, actions, P, r)
    b = [{0: {i: F(1, 3) for i in branches}},
         {s: {0: F(2, 5), 1: F(2, 5), 2: F(1, 5)} for s in branches}]
    e = [{0: {1: F(1)}}, {s: {2: F(1)} for s in branches}]
    return mdp, b, e, phi


def theorem31_bound(H, n, C_e, d, B=1.0, delta=0.05):
    """Right side of eq. (7)."""
    from .core import beta_radius
    beta = beta_radius(H, n, delta)
    inside = (4.0 * C_e / n) * (d * math.log(1 + n * B * B / d)
                                 + math.log(2 * H / delta))
    return (4 * H - 3) * beta * math.sqrt(inside)


def n_for_epsilon(H, C_e, d, eps, B=1.0, delta=0.05):
    """Smallest n (per block) with Theorem 3.1 bound <= eps, by
    doubling + bisection on the bound itself (not paper's eq. 24)."""
    lo, hi = 1, 1
    while theorem31_bound(H, hi, C_e, d, B, delta) > eps:
        hi *= 2
        if hi > 10 ** 18:
            return None
    while lo < hi:
        mid = (lo + hi) // 2
        if theorem31_bound(H, mid, C_e, d, B, delta) <= eps:
            hi = mid
        else:
            lo = mid + 1
    return lo


def fqe_population(mdp, b, e, phi, ridge=0.0):
    """Population fitted Q evaluation: backward ridge regression under
    logger occupancy with target Bellman backup of the fitted q.
    Returns J estimate sum_a e(a|s1) qhat0(s1,a) (float)."""
    H = mdp.H
    nu_b, _ = occupancy(mdp, b)
    qhat_next = None
    est = None
    for h in range(H - 1, -1, -1):
        d = len(next(iter(phi[h].values())))
        A = [[ridge if i == j else 0.0 for j in range(d)] for i in range(d)]
        y = [0.0] * d
        for (s, a) in mdp.pairs(h):
            w = float(nu_b[h][(s, a)])
            if w == 0:
                continue
            x = [float(v) for v in phi[h][(s, a)]]
            target = float(mdp.r[h][(s, a)])
            if h + 1 < H:
                target += sum(float(p) * sum(
                    float(e[h + 1][s2].get(a2, 0)) * qhat_next[(s2, a2)]
                    for a2 in mdp.actions)
                    for s2, p in mdp.P[h][(s, a)].items())
            for i in range(d):
                y[i] += w * x[i] * target
                for j in range(d):
                    A[i][j] += w * x[i] * x[j]
        # min-norm-ish: tiny ridge if singular
        try:
            theta = _solve_float(A, y)
        except ZeroDivisionError:
            A = [[A[i][j] + (1e-9 if i == j else 0) for j in range(d)]
                 for i in range(d)]
            theta = _solve_float(A, y)
        qhat = {(s, a): sum(float(phi[h][(s, a)][i]) * theta[i]
                            for i in range(d)) for (s, a) in mdp.pairs(h)}
        if h == 0:
            est = sum(float(p) * qhat[(mdp.s1, a)]
                      for a, p in e[0][mdp.s1].items())
        qhat_next = qhat
    return est


def is_dr_mc(mdp, b, e, n, reps, seed=0):
    """Importance sampling and doubly robust (oracle q^e) with KNOWN
    logger probabilities -- information Algorithm 1 does not get."""
    rng = random.Random(seed)
    q_e, v_e = q_values(mdp, e)
    j_e = float(v_e[0][mdp.s1])
    is_ests, dr_ests = [], []
    for _ in range(reps):
        is_sum = dr_sum = 0.0
        for _ in range(n):
            traj = sample_trajectory(mdp, b, rng, True)
            rho = 1.0
            ret = 0.0
            dr = float(v_e[0][mdp.s1])
            rho_prefix = 1.0
            for h, (s, a, rew) in enumerate(traj):
                pb = float(b[h][s].get(a, 0))
                pe = float(e[h][s].get(a, 0))
                ratio = pe / pb if pb > 0 else 0.0
                rho *= ratio
                ret += rew
                # DR increment: rho_prefix * ratio * (r + v_e(s') - q_e(s,a))
                # s' unknown from traj alone at last stage; use expectation
                # form with q_e: r - r_mean part only is not available, so
                # use standard per-decision DR with next state from traj.
                if h + 1 < mdp.H:
                    s_next = traj[h + 1][0]
                    v_next = float(v_e[h + 1][s_next])
                else:
                    v_next = 0.0
                dr += rho_prefix * ratio * (
                    rew + v_next - float(q_e[h][(s, a)]))
                rho_prefix *= ratio
            is_sum += rho * ret
            dr_sum += dr
        is_ests.append(is_sum / n)
        dr_ests.append(dr_sum / n)

    def stats(xs):
        mu = sum(xs) / len(xs)
        var = sum((x - mu) ** 2 for x in xs) / len(xs)
        rmse = math.sqrt(sum((x - j_e) ** 2 for x in xs) / len(xs))
        return mu, math.sqrt(var), rmse
    return {"J_e": j_e, "IS": stats(is_ests), "DR": stats(dr_ests)}
