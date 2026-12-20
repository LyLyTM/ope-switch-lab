"""Benchmark tables for ope-switch-lab (exact Fraction + seeded MC)."""
import itertools
import math
import random
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, ".")
from ope_switch_lab.core import (  # noqa: E402
    advantage, all_policy_dimension, beta_radius, coverage, coverage_all,
    coverage_mix_grid, coverage_separation, corrected_suffix_mean,
    deterministic_policies, dist_stats, exact_estimator_distribution,
    gap_decomposition, linear_mdp, mc_estimator, occupancy, q_values,
    q_vector, rank_exact, representable, replacement_policy,
    representation_separation, safe_correction, three_action_example)
from ope_switch_lab.extra import (  # noqa: E402
    fqe_population, is_dr_mc, n_for_epsilon, target_only_counterexample,
    theorem31_bound)


def table(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()

    table("1. Three-action example (paper Sec. 2.1), exact")
    rewards, delta, lam, dist, mean = three_action_example()
    print(f"rewards={rewards} Delta={delta} lambda={lam}")
    print(f"replacement dist={dist} mean={mean} (logger 1/2, target 1)")

    table("2. Lemma 2.1 safe correction: worst |Delta-g|/(2c) on grid")
    worst = F(0)
    for delta_num in range(-12, 13):
        delta = F(delta_num, 4)
        for c_num in range(1, 9):
            c = F(c_num, 4)
            for off in (-c, -c / 2, F(0), c / 2, c):
                g = safe_correction(delta + off, c, 3)
                worst = max(worst, abs(delta - g) / (2 * c))
    print(f"worst ratio = {worst} (lemma bound 1); "
          f"g=0 whenever |m|<=c by construction")

    table("3. Lemma 2.2 corrected suffix mean, exact check")
    mdp, b, e, phi = linear_mdp(3, F(1, 10))
    rng = random.Random(7)
    bad = 0
    for _ in range(30):
        lam = [{p: F(rng.randrange(5), 4) for p in mdp.pairs(h)}
               for h in range(3)]
        for h in range(3):
            for mean_, q in corrected_suffix_mean(mdp, b, e, lam, h).values():
                bad += mean_ != q
    print(f"30 random lambda x 3 stages: mismatches = {bad}")

    table("4. Gap decomposition eq.(10): constant lambda=t after root")
    j_e = q_values(mdp, e)[1][0][0]
    print(f"J(e)={float(j_e):.4f} J(b)={float(q_values(mdp, b)[1][0][0]):.4f}")
    for t in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        lam = [{p: t for p in mdp.pairs(h)} for h in range(3)]
        je, jr, terms = gap_decomposition(mdp, b, e, lam)
        print(f"t={float(t):.2f} J(rho_root_e)={float(jr):.4f} "
              f"gap={float(je-jr):.4f} terms={[round(float(x),4) for x in terms]}")

    table("5. Coverage vs logger rarity eps (linear MDP H=3)")
    for eps in (F(1, 2), F(1, 4), F(1, 10), F(1, 20), F(1, 50)):
        m2, b2, e2, _ = linear_mdp(3, eps)
        ce, arg = coverage(m2, e2, b2)
        print(f"eps={float(eps):.3f} C_e={float(ce):8.3f} at {arg} "
              f"C_all={float(coverage_all(m2, b2)):8.3f} "
              f"J(b)={float(q_values(m2,b2)[1][0][0]):.4f}")

    table("6. Realizability dimensions, linear MDP")
    print("all-policy dim per stage:",
          [all_policy_dimension(mdp, h) for h in range(3)], "(d=2)")
    slots = [(h, p) for h in range(3) for p in mdp.pairs(h)]
    vecs = []
    for vals in itertools.product([F(0), F(1)], repeat=len(slots)):
        lam = [{p: F(0) for p in mdp.pairs(h)} for h in range(3)]
        for (h, p), v in zip(slots, vals):
            lam[h][p] = v
        vecs.append(q_vector(mdp, replacement_policy(mdp, b, e, lam), 0))
    print(f"replacement q0 span dim over {len(vecs)} lambda vertices:",
          rank_exact(vecs))

    table("7. Target+logger realizable, replacement not (exact)")
    m3, b3, e3, phi3 = target_only_counterexample()
    for name, pi in (("logger", b3), ("target", e3)):
        print(name, "q0 =", q_vector(m3, pi, 0), "representable:",
              representable([phi3[0][p] for p in m3.pairs(0)],
                            q_vector(m3, pi, 0)))
    lam = [{p: F(0) for p in m3.pairs(0)}, {p: F(0) for p in m3.pairs(1)}]
    lam[1][(1, 0)] = F(1)
    rho = replacement_policy(m3, b3, e3, lam)
    print("replacement q0 =", q_vector(m3, rho, 0), "representable:",
          representable([phi3[0][p] for p in m3.pairs(0)],
                        q_vector(m3, rho, 0)),
          " C_e =", coverage(m3, e3, b3)[0])

    table("8. Representation separation (Prop 5.1 analogue), u=3/8")
    for m in (3, 4, 6, 8, 12):
        m4, b4, e4, phi4 = representation_separation(m)
        vecs = []
        for flip in [None] + list(range(1, m + 1)):
            pi = [{0: {1: F(1)}},
                  {s: {(2 if s == flip else 0): F(1)}
                   for s in range(1, m + 1)}]
            vecs.append(q_vector(m4, pi, 0))
        print(f"m={m:2d} C_e={coverage(m4,e4,b4)[0]} "
              f"J(e)={q_values(m4,e4)[1][0][0]} "
              f"J(b)={q_values(m4,b4)[1][0][0]} "
              f"all-policy witness rank={rank_exact(vecs)} (d=2 suffices "
              f"for replacements)")

    table("9. Coverage separation (Prop 5.2 analogue), u=3/8")
    for p in (F(1, 2), F(1, 4), F(1, 16), F(1, 64), F(0)):
        m5, b5, e5, phi5 = coverage_separation(3, p)
        cmix = coverage_mix_grid(m5, b5, e5, [F(0), F(1)])
        print(f"p={str(p):>5} C_e={coverage(m5,e5,b5)[0]} "
              f"C_mix(vertex grid)={cmix} C_all={coverage_all(m5,b5)} "
              f"J(e)={q_values(m5,e5)[1][0][0]}")

    table("10. Bellman completeness fails in coverage family")
    m5, b5, e5, phi5 = coverage_separation(3, F(1, 16))
    f2 = {(s, a): F(s - 3, 3) for (s, a) in m5.pairs(2)}
    backup = []
    for (s, a) in m5.pairs(1):
        backup.append(m5.r[1][(s, a)] + sum(
            pp * sum(e5[2][s2].get(a2, F(0)) * f2[(s2, a2)]
                     for a2 in m5.actions)
            for s2, pp in m5.P[1][(s, a)].items()))
    print("linear f2 backup at stage1 =", backup,
          "representable in phi1:",
          representable([phi5[1][p] for p in m5.pairs(1)], backup),
          "| all policy values representable:",
          all(representable([phi5[h][q] for q in m5.pairs(h)],
                            q_vector(m5, pi, h))
              for pi in deterministic_policies(m5) for h in range(3)))

    table("11. Exact estimator distribution, H=2, rewards at means")
    m6, b6, e6, phi6 = linear_mdp(2, F(1, 10))
    j6 = q_values(m6, e6)[1][0][0]
    print(f"J(e)={float(j6):.4f} C_e={float(coverage(m6,e6,b6)[0]):.2f}")
    for bm in (1.0, 0.01, 0.0):
        for n in (1, 2):
            dist = exact_estimator_distribution(m6, b6, e6, phi6, n, bm)
            mu, var, mse = dist_stats(dist, j6)
            print(f"beta_mult={bm:<5} n={n} support={len(dist):4d} "
                  f"E={float(mu):.4f} sd={math.sqrt(float(var)):.4f} "
                  f"rmse={math.sqrt(float(mse)):.4f}")

    table("12. Algorithm 1 MC vs beta multiplier (H=3, eps=1/10, "
          "C_e=16.28, 200 reps)")
    for n in (20, 100, 500, 1000):
        for bm in (1.0, 0.03, 0.01, 0.003, 0.0):
            r = mc_estimator(mdp, b, e, phi, n, 200, seed=3, beta_mult=bm)
            print(f"n={n:5d} beta_mult={bm:<6} beta={beta_radius(3,n)*bm:7.2f} "
                  f"bias={r['est'][0]-r['J_e']:+.4f} sd={r['est'][1]:.4f} "
                  f"rmse={r['est'][2]:.4f} frac_g!=0={r['frac_nonzero_g']:.2f} "
                  f"naive_rmse={r['naive'][2]:.4f}")

    table("13. RMSE vs coverage eps (n=200/block, beta_mult=0.01, 200 reps)")
    for eps in (F(1, 2), F(1, 4), F(1, 10), F(1, 20), F(1, 50)):
        m2, b2, e2, phi2 = linear_mdp(3, eps)
        ce = float(coverage(m2, e2, b2)[0])
        r = mc_estimator(m2, b2, e2, phi2, 200, 200, seed=4, beta_mult=0.01)
        print(f"eps={float(eps):.3f} C_e={ce:8.2f} sqrt(C_e)={math.sqrt(ce):6.2f} "
              f"bias={r['est'][0]-r['J_e']:+.4f} rmse={r['est'][2]:.4f} "
              f"rmse/sqrt(C_e)={r['est'][2]/math.sqrt(ce):.4f}")

    table("14. Theorem 3.1 bound (eq.7) vacuity, H=3 d=2 B=1 delta=0.05")
    for ce in (4.0, 16.28):
        for n in (100, 10_000, 10 ** 6, 10 ** 8):
            print(f"C_e={ce:<6} n/block={n:>10,} bound="
                  f"{theorem31_bound(3, n, ce, 2):10.3f} (trivial range H=3)")
        for eps in (0.5, 0.1):
            ns = n_for_epsilon(3, ce, 2, eps)
            print(f"C_e={ce:<6} eps={eps}: n/block needed by bound = {ns:,}")

    table("15. Baselines at n=200 (IS/DR know logger; Alg1 does not)")
    r = mc_estimator(mdp, b, e, phi, 200, 200, seed=6, beta_mult=0.01)
    isdr = is_dr_mc(mdp, b, e, 200, 200, seed=6)
    print(f"J(e)={r['J_e']:.4f} naive rmse={r['naive'][2]:.4f} "
          f"Alg1(beta x0.01) rmse={r['est'][2]:.4f}")
    print(f"IS rmse={isdr['IS'][2]:.4f} DR(oracle q^e) rmse={isdr['DR'][2]:.4f} "
          f"FQE population={fqe_population(mdp,b,e,phi):.4f} (exact here: "
          f"linear MDP)")

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
