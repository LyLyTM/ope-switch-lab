"""Exact small-MDP laboratory for target-covered off-policy evaluation
via policy replacement (Zhao & Qin, arXiv:2612.28655).

Everything population-level is computed with fractions.Fraction:
occupancies, coverage coefficients, replacement-policy values,
corrected-suffix conditional means (Lemma 2.2), the gap decomposition
(eq. 10), linear-realizability ranks, and the two separation families
(Propositions 5.1/5.2 analogues).  The estimator of Algorithm 1 is
implemented in float for Monte Carlo, and its exact sampling
distribution is enumerated for tiny block sizes.
"""
from fractions import Fraction as F
from itertools import product
import math
import random

# ---------------------------------------------------------------- MDP
# Layered MDP: stages 0..H-1 (paper: 1..H).  states[h] list, actions list,
# P[h][(s,a)] = {s': prob}, r[h][(s,a)] = mean reward in [0,1].
# A policy pi[h][s] = {a: prob}.  Initial state s1 = states[0][0] unless given.

class MDP:
    def __init__(self, states, actions, P, r, s1=None):
        self.states = states
        self.actions = actions
        self.P = P
        self.r = r
        self.H = len(states) - 1
        self.s1 = states[0][0] if s1 is None else s1

    def pairs(self, h):
        return [(s, a) for s in self.states[h] for a in self.actions]


def q_values(mdp, pi):
    """Exact action values q[h][(s,a)] and state values v[h][s]."""
    H = mdp.H
    q = [dict() for _ in range(H)]
    v = [dict() for _ in range(H + 1)]
    for s in mdp.states[H]:
        v[H][s] = F(0)
    for h in range(H - 1, -1, -1):
        for (s, a) in mdp.pairs(h):
            q[h][(s, a)] = mdp.r[h][(s, a)] + sum(
                p * v[h + 1][s2] for s2, p in mdp.P[h][(s, a)].items())
        for s in mdp.states[h]:
            v[h][s] = sum(p * q[h][(s, a)] for a, p in pi[h][s].items())
    return q, v


def occupancy(mdp, pi):
    """nu[h][(s,a)] = P_pi(S_h=s, A_h=a); d[h][s] state occupancy."""
    H = mdp.H
    d = [{s: F(0) for s in mdp.states[h]} for h in range(H + 1)]
    d[0][mdp.s1] = F(1)
    nu = []
    for h in range(H):
        nu_h = {}
        for (s, a) in mdp.pairs(h):
            nu_h[(s, a)] = d[h][s] * pi[h][s].get(a, F(0))
        nu.append(nu_h)
        for (s, a), w in nu_h.items():
            if w:
                for s2, p in mdp.P[h][(s, a)].items():
                    d[h + 1][s2] += w * p
    return nu, d


def coverage(mdp, target, logger):
    """C_e = max nu^e/mu (Assumption 2), with 0/0=0, x/0=inf (None)."""
    nu_e, _ = occupancy(mdp, target)
    nu_b, _ = occupancy(mdp, logger)
    best, arg = F(0), None
    for h in range(mdp.H):
        for pair in mdp.pairs(h):
            num, den = nu_e[h][pair], nu_b[h][pair]
            if num == 0:
                continue
            if den == 0:
                return None, (h, pair)
            ratio = num / den
            if ratio > best:
                best, arg = ratio, (h, pair)
    return best, arg


def max_reach(mdp, h_target, s_target):
    """Max over all policies of P(S_{h_target}=s_target), exact DP."""
    val = {s: F(1) if s == s_target else F(0) for s in mdp.states[h_target]}
    for h in range(h_target - 1, -1, -1):
        new = {}
        for s in mdp.states[h]:
            new[s] = max(
                sum(p * val[s2] for s2, p in mdp.P[h][(s, a)].items())
                for a in mdp.actions)
        val = new
    return val[mdp.s1]


def coverage_all(mdp, logger):
    """C_all = sup over all policies of occupancy ratio vs logger."""
    nu_b, _ = occupancy(mdp, logger)
    best = F(0)
    for h in range(mdp.H):
        for (s, a) in mdp.pairs(h):
            reach = max_reach(mdp, h, s)  # then take a w.p. 1
            den = nu_b[h][(s, a)]
            if reach == 0:
                continue
            if den == 0:
                return None
            best = max(best, reach / den)
    return best


def mixture_policy(mdp, b, e, t):
    """Statewise mixture (1-t)b + t e; t scalar or dict[(h,s)]."""
    pi = []
    for h in range(mdp.H):
        stage = {}
        for s in mdp.states[h]:
            th = t[(h, s)] if isinstance(t, dict) else t
            stage[s] = {a: (1 - th) * b[h][s].get(a, F(0))
                        + th * e[h][s].get(a, F(0)) for a in mdp.actions}
        pi.append(stage)
    return pi


def coverage_mix_grid(mdp, b, e, grid):
    """Max mixture coverage over per-state t in grid (exact rationals).

    The true C_mix is a supremum over t in [0,1] per state; occupancy is
    multilinear in the t's, so extremes are approached at vertices, but
    a ratio of multilinear functions need not peak at a vertex in
    general.  We report the grid maximum and label it as such; for the
    separation family the maximiser is a vertex, checked separately.
    """
    slots = [(h, s) for h in range(mdp.H) for s in mdp.states[h]]
    best = F(0)
    for ts in product(grid, repeat=len(slots)):
        pi = mixture_policy(mdp, b, e, dict(zip(slots, ts)))
        c, _ = coverage(mdp, pi, b)
        if c is None:
            return None
        best = max(best, c)
    return best


# ------------------------------------------------------- replacement
def replacement_policy(mdp, b, e, lam):
    """T_{b,e}(lambda), eq. (3). lam[h][(s,a)] in [0,1]."""
    pi = []
    for h in range(mdp.H):
        stage = {}
        for s in mdp.states[h]:
            dist = {a: F(0) for a in mdp.actions}
            for a in mdp.actions:
                w = b[h][s].get(a, F(0))
                if not w:
                    continue
                l = lam[h][(s, a)]
                dist[a] += w * (1 - l)
                for a2 in mdp.actions:
                    dist[a2] += w * l * e[h][s].get(a2, F(0))
            stage[s] = dist
        pi.append(stage)
    return pi


def advantage(mdp, e, q_rho, h, s, a):
    """Delta_h^{rho,e}(s,a) = E_{a'~e} q_rho(s,a') - q_rho(s,a)."""
    return sum(p * q_rho[h][(s, a2)] for a2, p in e[h][s].items()) \
        - q_rho[h][(s, a)]


def safe_correction(m, c, H):
    """s_H(m,c), eq. (2): interval point closest to zero, clipped."""
    if abs(m) <= c:
        g = F(0)
    else:
        g = (abs(m) - c) if m > 0 else -(abs(m) - c)
    return max(F(-H), min(F(H), g))


def trajectories(mdp, pi):
    """Enumerate all trajectories with positive prob under pi.

    Each: (prob, [(s,a,r_mean), ...], final_state).  Rewards are taken
    at their means here; reward noise is added separately where needed.
    """
    out = []

    def rec(h, s, prob, path):
        if h == mdp.H:
            out.append((prob, list(path), s))
            return
        for a, pa in pi[h][s].items():
            if not pa:
                continue
            for s2, ps in mdp.P[h][(s, a)].items():
                if not ps:
                    continue
                path.append((s, a, mdp.r[h][(s, a)]))
                rec(h + 1, s2, prob * pa * ps, path)
                path.pop()

    rec(0, mdp.s1, F(1), [])
    return out


def corrected_suffix_mean(mdp, b, e, lam, h):
    """Lemma 2.2 check: for each (s,a) at stage h, exact conditional
    mean under b of suffix rewards + future corrections, vs q^rho."""
    rho = replacement_policy(mdp, b, e, lam)
    q_rho, _ = q_values(mdp, rho)
    g = [dict() for _ in range(mdp.H)]
    for t in range(mdp.H):
        for (s, a) in mdp.pairs(t):
            g[t][(s, a)] = lam[t][(s, a)] * advantage(mdp, e, q_rho, t, s, a)
    num, den = {}, {}
    for prob, path, _ in trajectories(mdp, b):
        s_h, a_h = path[h][0], path[h][1]
        label = sum(path[t][2] for t in range(h, mdp.H)) + sum(
            g[t][(path[t][0], path[t][1])] for t in range(h + 1, mdp.H))
        key = (s_h, a_h)
        num[key] = num.get(key, F(0)) + prob * label
        den[key] = den.get(key, F(0)) + prob
    return {k: (num[k] / den[k], q_rho[h][k]) for k in den}


def gap_decomposition(mdp, b, e, lam):
    """Eq. (10): J(e)-J(rho) with rho_0 replaced by e_0, decomposed
    into per-stage target-weighted uncorrected advantages."""
    rho = replacement_policy(mdp, b, e, lam)
    rho_root_e = [e[0]] + rho[1:]
    q_rho, v_rho = q_values(mdp, rho)
    _, v_e = q_values(mdp, e)
    _, d_e = occupancy(mdp, e)
    terms = []
    for h in range(1, mdp.H):
        term = F(0)
        for s in mdp.states[h]:
            for a in mdp.actions:
                delta = advantage(mdp, e, q_rho, h, s, a)
                g = lam[h][(s, a)] * delta
                term += d_e[h][s] * b[h][s].get(a, F(0)) * (delta - g)
        terms.append(term)
    j_e = v_e[0][mdp.s1]
    j_rho_root = sum(p * q_rho[0][(mdp.s1, a)]
                     for a, p in e[0][mdp.s1].items())
    return j_e, j_rho_root, terms


# ------------------------------------------------- linear realizability
def rank_exact(rows):
    """Rank of a list of Fraction vectors (Gaussian elimination)."""
    rows = [list(r) for r in rows if any(r)]
    if not rows:
        return 0
    ncols = len(rows[0])
    rank = 0
    for c in range(ncols):
        piv = next((i for i in range(rank, len(rows)) if rows[i][c]), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        pv = rows[rank][c]
        rows[rank] = [x / pv for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][c]:
                f = rows[i][c]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def representable(phi_rows, q_vec):
    """Is q_vec in the column span of feature matrix phi_rows?  Exact."""
    base = rank_exact([list(r) for r in zip(*phi_rows)]) if phi_rows else 0
    aug = [list(r) + [q_vec[i]] for i, r in enumerate(phi_rows)]
    aug_rank = rank_exact([list(r) for r in zip(*aug)])
    return aug_rank == base


def solve_exact(A, y):
    """One exact solution of A theta = y (free vars 0), or None."""
    n = len(A)
    d = len(A[0]) if n else 0
    rows = [list(A[i]) + [y[i]] for i in range(n)]
    where = [-1] * d
    r = 0
    for c in range(d):
        piv = next((i for i in range(r, n) if rows[i][c]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][c]
        rows[r] = [x / pv for x in rows[r]]
        for i in range(n):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [x - f * z for x, z in zip(rows[i], rows[r])]
        where[c] = r
        r += 1
    for i in range(n):
        if all(rows[i][c] == 0 for c in range(d)) and rows[i][d] != 0:
            return None
    theta = [F(0)] * d
    for c in range(d):
        if where[c] >= 0:
            theta[c] = rows[where[c]][d]
    return theta


def q_vector(mdp, pi, h):
    q, _ = q_values(mdp, pi)
    return [q[h][pair] for pair in mdp.pairs(h)]


def deterministic_policies(mdp):
    slots = [(h, s) for h in range(mdp.H) for s in mdp.states[h]]
    for acts in product(mdp.actions, repeat=len(slots)):
        pi = [{s: {} for s in mdp.states[h]} for h in range(mdp.H)]
        for (h, s), a in zip(slots, acts):
            pi[h][s] = {a: F(1)}
        yield pi


def all_policy_dimension(mdp, h):
    """Dimension of span{q_h^pi : all pi} = min feature dim for
    all-policy realizability at stage h (exact, via deterministic pi:
    q is multilinear in pi so deterministic extremes span it)."""
    vecs = [q_vector(mdp, pi, h) for pi in deterministic_policies(mdp)]
    return rank_exact(vecs)


def replacement_dimension(mdp, b, e, h, lam_values=(F(0), F(1, 2), F(1))):
    """Span dimension of q_h^rho over a lambda grid (vertices + centre).
    q^rho is multilinear in lambda, so vertices span the whole class."""
    slots = [(t, pair) for t in range(mdp.H) for pair in mdp.pairs(t)]
    vecs = []
    for vals in product(lam_values, repeat=len(slots)):
        lam = [{pair: F(0) for pair in mdp.pairs(t)} for t in range(mdp.H)]
        for (t, pair), val in zip(slots, vals):
            lam[t][pair] = val
        rho = replacement_policy(mdp, b, e, lam)
        vecs.append(q_vector(mdp, rho, h))
    return rank_exact(vecs)


# --------------------------------------------------------- families
def linear_mdp(H=3, eps=F(1, 10)):
    """All-policy linear MDP, d=2: phi(s,a)=(f,1-f), reward and next
    state both affine in f, so every q^pi is linear in phi.
    Logger takes the target's preferred action with prob eps-ish."""
    # f[s][a]
    f = {0: {0: F(4, 5), 1: F(1, 5)}, 1: {0: F(3, 5), 1: F(2, 5)}}
    states = [[0, 1] for _ in range(H + 1)]
    actions = [0, 1]
    P, r, phi = [], [], []
    for h in range(H):
        Ph, rh, phih = {}, {}, {}
        u, w = F(9, 10) - h * F(1, 10), F(1, 10) + h * F(1, 10)
        p1, p0 = F(4, 5), F(1, 5)          # P(s'=1) = f*p1+(1-f)*p0
        for s in (0, 1):
            for a in actions:
                fv = f[s][a]
                rh[(s, a)] = fv * u + (1 - fv) * w
                q1 = fv * p1 + (1 - fv) * p0
                Ph[(s, a)] = {0: 1 - q1, 1: q1}
                phih[(s, a)] = (fv, 1 - fv)
        P.append(Ph); r.append(rh); phi.append(phih)
    mdp = MDP(states, actions, P, r)
    # target prefers action 0 in state 0, action 1 in state 1
    e = [{0: {0: F(9, 10), 1: F(1, 10)}, 1: {0: F(1, 10), 1: F(9, 10)}}
         for _ in range(H)]
    b = [{0: {0: eps, 1: 1 - eps}, 1: {0: 1 - eps, 1: eps}}
         for _ in range(H)]
    return mdp, b, e, phi


def representation_separation(m=4, u=F(3, 8)):
    """Proposition 5.1 analogue. H=2. Root actions i=1..m lead to
    branch x_i; at a branch, actions 0,1 (logger/target support) pay
    u, action 2 (unlogged, untargeted) pays 1.  d=2 features.
    Root reward offset: action i pays c_i known."""
    branches = list(range(1, m + 1))
    states = [[0], branches, [99]]
    actions = list(range(m + 1))
    c = {i: (F(0) if i == 1 else F(1, 4)) for i in branches}
    P = [{}, {}]
    r = [{}, {}]
    phi = [{}, {}]
    for a in actions:
        tgt = a if a in branches else branches[0]
        P[0][(0, a)] = {tgt: F(1)}
        r[0][(0, a)] = c.get(a, F(0))
        phi[0][(0, a)] = (1 - c.get(a, F(0)), c.get(a, F(0)))  # theta=(u,u+1)
    for s in branches:
        for a in actions:
            P[1][(s, a)] = {99: F(1)}
            r[1][(s, a)] = u if a in (0, 1) else F(1)
            phi[1][(s, a)] = (F(1), F(0)) if a in (0, 1) else (F(0), F(1))
    mdp = MDP(states, actions, P, r)
    # logger: root uniform-ish over branches with mass 1/2 on branch1?
    # Paper: C_e=4, logger return u+1/8.  Target: root action1 w.p.1?
    # Choose: e root = action1; b root: 1/4 on 1, rest spread; branch
    # b: (1/2,1/2,0..), e branch: action0.  Root offset c1=1/(4m).
    b = [{0: {i: (F(1, 2) if i == 1 else F(1, 2) / (m - 1))
              for i in branches}},
         {s: {0: F(1, 2), 1: F(1, 2)} for s in branches}]
    e = [{0: {1: F(1)}}, {s: {0: F(1)} for s in branches}]
    return mdp, b, e, phi


def coverage_separation(m=3, p=F(1, 16), u=F(3, 8)):
    """Proposition 5.2 analogue. H=3. Root: left l / right r.
    Target goes right, J(e)=u, C_e=4.  Logger enters left w.p. 1/2
    and there takes action 1 w.p. p; a mixture can take it always,
    giving ratio ~2/p at (l,1) at stage 2 (0-indexed 1)."""
    # stage0: state 0, actions 0=left,1=right (extra actions = right)
    # stage1: states l=1, r=2 ; stage2: states 3..(3+m-1) last layer
    last = list(range(3, 3 + m))
    states = [[0], [1, 2], last, [99]]
    actions = [0, 1]
    P = [{}, {}, {}]
    r = [{}, {}, {}]
    phi = [{}, {}, {}]
    P[0][(0, 0)] = {1: F(1)}; P[0][(0, 1)] = {2: F(1)}
    r[0][(0, 0)] = F(0); r[0][(0, 1)] = F(0)
    phi[0][(0, 0)] = (F(1), F(0), F(0)); phi[0][(0, 1)] = (F(0), F(1), F(0))
    # stage1: from r both actions -> last[0], reward u at stage2 there;
    # from l action a -> last[a % m], rewards arranged so all policy
    # values are d=3 linear: stage2 reward depends only on state via
    # feature; make stage1 reward 0 and stage2 mean = u everywhere
    # except distinguishing successors for Bellman incompleteness.
    for s in (1, 2):
        for a in actions:
            P[1][(s, a)] = {last[a % m] if s == 1 else last[0]: F(1)}
            r[1][(s, a)] = F(0)
            phi[1][(s, a)] = (F(1), F(0), F(0)) if s == 2 else (F(0), F(1), F(0))
    for j, s in enumerate(last):
        for a in actions:
            P[2][(s, a)] = {99: F(1)}
            r[2][(s, a)] = u
            phi[2][(s, a)] = (F(m - j, m), F(j, m), F(0))
    mdp = MDP(states, actions, P, r)
    b = [{0: {0: F(1, 2), 1: F(1, 2)}},
         {1: {0: 1 - p, 1: p}, 2: {0: F(1, 2), 1: F(1, 2)}},
         {s: {0: F(1, 2), 1: F(1, 2)} for s in last}]
    e = [{0: {1: F(1)}},
         {1: {1: F(1)}, 2: {0: F(1)}},
         {s: {0: F(1)} for s in last}]
    return mdp, b, e, phi


def three_action_example():
    """Paper Sec. 2.1: rewards (0,1/2,1), logger uniform, target
    action 2, corrections (1/2,0,0) -> dist (1/6,1/3,1/2), mean 2/3."""
    rewards = [F(0), F(1, 2), F(1)]
    b = [F(1, 3)] * 3
    delta = [rewards[2] - rewards[a] for a in range(3)]
    g = [F(1, 2), F(0), F(0)]
    lam = [g[a] / delta[a] if delta[a] else F(0) for a in range(3)]
    dist = [F(0)] * 3
    for a in range(3):
        dist[a] += b[a] * (1 - lam[a])
        dist[2] += b[a] * lam[a]
    mean = sum(dist[a] * rewards[a] for a in range(3))
    return rewards, delta, lam, dist, mean


# ------------------------------------------------------- Algorithm 1
def beta_radius(H, n, delta=0.05):
    return H + 3 * H * math.sqrt(2 * H * math.log(8 * n * H * H / delta))


def _solve_float(A, y):
    d = len(y)
    M = [row[:] + [y[i]] for i, row in enumerate(A)]
    for c in range(d):
        piv = max(range(c, d), key=lambda i: abs(M[i][c]))
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for i in range(d):
            if i != c and M[i][c]:
                f = M[i][c]
                M[i] = [x - f * z for x, z in zip(M[i], M[c])]
    return [M[i][d] for i in range(d)]


def _inv_float(A):
    d = len(A)
    cols = []
    for j in range(d):
        e = [1.0 if i == j else 0.0 for i in range(d)]
        cols.append(_solve_float(A, e))
    return [[cols[j][i] for j in range(d)] for i in range(d)]


def algorithm1(mdp, e, phi, blocks, beta_mult=1.0, delta=0.05,
               return_diag=False):
    """Algorithm 1 (float). blocks[h] = list of trajectories, each a
    list of (s,a,reward_float).  Features used as psi directly
    (callers supply normalised features; B absorbed in beta_mult)."""
    H = mdp.H
    n = len(blocks[0])
    beta = beta_mult * beta_radius(H, n, delta)
    g = [dict() for _ in range(H)]          # corrections per stage
    diag = {"beta": beta, "g": g, "theta": [None] * H, "w": [None] * H}
    qhat_e_root = None
    for h in range(H - 1, -1, -1):
        d = len(next(iter(phi[h].values())))
        V = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        rhs = [0.0] * d
        for traj in blocks[h]:
            s, a, _ = traj[h]
            x = [float(v) for v in phi[h][(s, a)]]
            y = sum(traj[t][2] for t in range(h, H)) + sum(
                g[t].get((traj[t][0], traj[t][1]), 0.0)
                for t in range(h + 1, H))
            for i in range(d):
                rhs[i] += x[i] * y
                for j in range(d):
                    V[i][j] += x[i] * x[j]
        theta = _solve_float(V, rhs)
        Vinv = _inv_float(V)
        diag["theta"][h] = theta

        def qhat(s, a, h=h, theta=theta):
            val = sum(float(phi[h][(s, a)][i]) * theta[i]
                      for i in range(len(theta)))
            return min(float(H), max(0.0, val))

        def width(s, a, h=h, Vinv=Vinv):
            x = [float(v) for v in phi[h][(s, a)]]
            quad = sum(x[i] * Vinv[i][j] * x[j]
                       for i in range(len(x)) for j in range(len(x)))
            return min(1.0, math.sqrt(max(0.0, quad)))

        diag["w"][h] = {(s, a): width(s, a) for (s, a) in mdp.pairs(h)}
        if h == 0:
            qhat_e_root = sum(float(p) * qhat(mdp.s1, a)
                              for a, p in e[0][mdp.s1].items())
        if h >= 1:
            for s in mdp.states[h]:
                qe = sum(float(p) * qhat(s, a) for a, p in e[h][s].items())
                wbar = sum(float(p) * width(s, a)
                           for a, p in e[h][s].items())
                for a in mdp.actions:
                    m_ = qe - qhat(s, a)
                    c_ = beta * (wbar + width(s, a))
                    gv = 0.0 if abs(m_) <= c_ else \
                        math.copysign(abs(m_) - c_, m_)
                    g[h][(s, a)] = max(-float(H), min(float(H), gv))
    if return_diag:
        return qhat_e_root, diag
    return qhat_e_root


def sample_trajectory(mdp, b, rng, reward_noise=True):
    traj = []
    s = mdp.s1
    for h in range(mdp.H):
        acts = list(b[h][s].items())
        x, acc, a = rng.random(), 0.0, acts[-1][0]
        for act, p in acts:
            acc += float(p)
            if x < acc:
                a = act
                break
        mean = float(mdp.r[h][(s, a)])
        rew = (1.0 if rng.random() < mean else 0.0) if reward_noise else mean
        traj.append((s, a, rew))
        nxt = list(mdp.P[h][(s, a)].items())
        x, acc, s = rng.random(), 0.0, nxt[-1][0]
        for s2, p in nxt:
            acc += float(p)
            if x < acc:
                s = s2
                break
    return traj


def mc_estimator(mdp, b, e, phi, n, reps, seed=0, beta_mult=1.0,
                 reward_noise=True):
    rng = random.Random(seed)
    _, v_e = q_values(mdp, e)
    j_e = float(v_e[0][mdp.s1])
    # precomputed float tables for fast sampling
    act_tab, nxt_tab, rew_tab = [], [], []
    for h in range(mdp.H):
        at, nt, rt = {}, {}, {}
        for s in mdp.states[h]:
            cum, acc = [], 0.0
            for a in mdp.actions:
                acc += float(b[h][s].get(a, 0))
                cum.append((acc, a))
            at[s] = cum
            for a in mdp.actions:
                cum2, acc2 = [], 0.0
                for s2, pp in mdp.P[h][(s, a)].items():
                    acc2 += float(pp)
                    cum2.append((acc2, s2))
                nt[(s, a)] = cum2
                rt[(s, a)] = float(mdp.r[h][(s, a)])
        act_tab.append(at); nxt_tab.append(nt); rew_tab.append(rt)

    def fast_traj():
        traj, s = [], mdp.s1
        for h in range(mdp.H):
            x = rng.random()
            a = next(a for c, a in act_tab[h][s] if x < c or c >= 1.0)
            mean = rew_tab[h][(s, a)]
            rew = (1.0 if rng.random() < mean else 0.0) \
                if reward_noise else mean
            traj.append((s, a, rew))
            x = rng.random()
            s = next(s2 for c, s2 in nxt_tab[h][(s, a)] if x < c or c >= 1.0)
        return traj

    ests, naive, nonzero_g = [], [], 0
    for _ in range(reps):
        blocks = [[fast_traj() for _ in range(n)] for _ in range(mdp.H)]
        est, diag = algorithm1(mdp, e, phi, blocks, beta_mult,
                               return_diag=True)
        ests.append(est)
        if any(abs(v) > 1e-12 for stage in diag["g"] for v in stage.values()):
            nonzero_g += 1
        naive.append(sum(sum(t[2] for t in traj) for traj in blocks[0]) / n)
    def stats(xs):
        mu = sum(xs) / len(xs)
        var = sum((x - mu) ** 2 for x in xs) / len(xs)
        rmse = math.sqrt(sum((x - j_e) ** 2 for x in xs) / len(xs))
        return mu, math.sqrt(var), rmse
    return {"J_e": j_e, "est": stats(ests), "naive": stats(naive),
            "frac_nonzero_g": nonzero_g / reps, "ests": ests}


def exact_estimator_distribution(mdp, b, e, phi, n, beta_mult=1.0):
    """Exact distribution of Algorithm 1 for tiny n: enumerate every
    dataset (H blocks x n trajectories over finite trajectory support,
    rewards at means -- no reward noise) with exact probabilities."""
    support = trajectories(mdp, b)   # (prob, path with mean rewards, _)
    trajs = [[(s, a, float(r)) for (s, a, r) in path]
             for _, path, _ in support]
    probs = [p for p, _, _ in support]
    k = len(trajs)
    total_slots = mdp.H * n
    dist = {}
    for idxs in product(range(k), repeat=total_slots):
        prob = F(1)
        for i in idxs:
            prob *= probs[i]
        blocks = [[trajs[idxs[h * n + j]] for j in range(n)]
                  for h in range(mdp.H)]
        est = algorithm1(mdp, e, phi, blocks, beta_mult)
        key = round(est, 9)
        dist[key] = dist.get(key, F(0)) + prob
    return dist


def dist_stats(dist, j_e):
    mu = sum(F(str(x)) * p for x, p in dist.items())
    var = sum(p * (F(str(x)) - mu) ** 2 for x, p in dist.items())
    mse = sum(p * (F(str(x)) - j_e) ** 2 for x, p in dist.items())
    return mu, var, mse
