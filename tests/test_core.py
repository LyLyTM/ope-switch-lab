import itertools
import math
import random
import unittest
from fractions import Fraction as F

from ope_switch_lab.core import (
    advantage, algorithm1, all_policy_dimension, beta_radius, coverage,
    coverage_all, coverage_mix_grid, coverage_separation,
    corrected_suffix_mean, deterministic_policies,
    exact_estimator_distribution, dist_stats, gap_decomposition,
    linear_mdp, mc_estimator, mixture_policy, occupancy, q_values,
    q_vector, rank_exact, representable, replacement_policy,
    representation_separation, safe_correction, solve_exact,
    three_action_example, trajectories)
from ope_switch_lab.extra import (
    fqe_population, is_dr_mc, n_for_epsilon, target_only_counterexample,
    theorem31_bound)


class TestSafeCorrection(unittest.TestCase):
    def test_lemma21_grid(self):
        for H in (1, 2, 3):
            for delta_num in range(-12, 13):
                delta = F(delta_num, 4)
                if abs(delta) > H:
                    continue
                for c_num in range(0, 9):
                    c = F(c_num, 4)
                    for m_off in (-c, -c / 2, F(0), c / 2, c):
                        m = delta + m_off
                        g = safe_correction(m, c, H)
                        self.assertLessEqual(abs(delta - g), 2 * c)
                        if delta == 0:
                            self.assertEqual(g, 0)
                        else:
                            lam = g / delta
                            self.assertGreaterEqual(lam, 0)
                            self.assertLessEqual(lam, 1)

    def test_interval_contains_zero_no_correction(self):
        self.assertEqual(safe_correction(F(1, 3), F(1, 2), 3), 0)
        self.assertEqual(safe_correction(F(-1, 3), F(1, 3), 3), 0)

    def test_clipping(self):
        self.assertEqual(safe_correction(F(10), F(0), 3), 3)
        self.assertEqual(safe_correction(F(-10), F(1), 3), -3)

    def test_invalid_interval_can_overshoot(self):
        # m has wrong sign vs Delta: correction is not lambda*Delta.
        g = safe_correction(F(-1), F(1, 4), 3)
        self.assertEqual(g, F(-3, 4))
        self.assertLess(g / F(1, 2), 0)


class TestReplacementIdentities(unittest.TestCase):
    def setUp(self):
        self.mdp, self.b, self.e, self.phi = linear_mdp(3, F(1, 10))

    def test_lambda_zero_is_logger_one_is_target(self):
        mdp, b, e = self.mdp, self.b, self.e
        lam0 = [{p: F(0) for p in mdp.pairs(h)} for h in range(3)]
        lam1 = [{p: F(1) for p in mdp.pairs(h)} for h in range(3)]
        self.assertEqual(replacement_policy(mdp, b, e, lam0),
                         [{s: {a: b[h][s].get(a, F(0)) for a in mdp.actions}
                           for s in mdp.states[h]} for h in range(3)])
        rho1 = replacement_policy(mdp, b, e, lam1)
        for h in range(3):
            for s in mdp.states[h]:
                for a in mdp.actions:
                    self.assertEqual(rho1[h][s][a], e[h][s].get(a, F(0)))

    def test_lemma22_exact_random_lambda(self):
        rng = random.Random(7)
        for _ in range(10):
            lam = [{p: F(rng.randrange(5), 4) for p in self.mdp.pairs(h)}
                   for h in range(3)]
            for h in range(3):
                res = corrected_suffix_mean(self.mdp, self.b, self.e, lam, h)
                for mean, q in res.values():
                    self.assertEqual(mean, q)

    def test_gap_decomposition_exact(self):
        rng = random.Random(11)
        for _ in range(10):
            lam = [{p: F(rng.randrange(5), 4) for p in self.mdp.pairs(h)}
                   for h in range(3)]
            j_e, j_rho, terms = gap_decomposition(
                self.mdp, self.b, self.e, lam)
            self.assertEqual(j_e - j_rho, sum(terms))

    def test_gap_zero_when_lambda_one_after_root(self):
        lam = [{p: F(1) for p in self.mdp.pairs(h)} for h in range(3)]
        j_e, j_rho, terms = gap_decomposition(self.mdp, self.b, self.e, lam)
        self.assertEqual(j_e, j_rho)
        self.assertTrue(all(t == 0 for t in terms))

    def test_three_action_example(self):
        rewards, delta, lam, dist, mean = three_action_example()
        self.assertEqual(dist, [F(1, 6), F(1, 3), F(1, 2)])
        self.assertEqual(mean, F(2, 3))
        self.assertEqual(lam, [F(1, 2), F(0), F(0)])

    def test_action_dependent_not_statewise_mixture(self):
        # dist (1/6,1/3,1/2) cannot be (1-t)uniform + t*delta_2,
        # which forces equal mass on actions 0 and 1.
        _, _, _, dist, _ = three_action_example()
        self.assertNotEqual(dist[0], dist[1])


class TestCoverage(unittest.TestCase):
    def test_linear_mdp_coverage_values(self):
        mdp, b, e, _ = linear_mdp(3, F(1, 10))
        ce, _ = coverage(mdp, e, b)
        self.assertEqual(ce, F(1449, 89))
        self.assertEqual(coverage_all(mdp, b), F(1700, 89))
        self.assertLessEqual(ce, coverage_all(mdp, b))

    def test_coverage_infinite_when_unlogged_target_action(self):
        mdp, b, e, _ = representation_separation(3)
        # target branch action 0 is logged; make logger never take it
        b2 = [b[0], {s: {1: F(1)} for s in mdp.states[1]}]
        ce, _ = coverage(mdp, e, b2)
        self.assertIsNone(ce)

    def test_mixture_coverage_between(self):
        mdp, b, e, _ = linear_mdp(2, F(1, 10))
        ce, _ = coverage(mdp, e, b)
        cmix = coverage_mix_grid(mdp, b, e, [F(0), F(1)])
        self.assertGreaterEqual(cmix, ce)
        self.assertLessEqual(cmix, coverage_all(mdp, b))

    def test_occupancy_sums_to_one(self):
        mdp, b, e, _ = linear_mdp(3, F(1, 10))
        for pi in (b, e):
            nu, d = occupancy(mdp, pi)
            for h in range(3):
                self.assertEqual(sum(nu[h].values()), 1)
                self.assertEqual(sum(d[h].values()), 1)

    def test_target_weighted_domination_eq11(self):
        # d^e_h(s) b(a|s) <= C_e mu_h(s,a) and nu^e <= C_e mu
        mdp, b, e, _ = linear_mdp(3, F(1, 20))
        ce, _ = coverage(mdp, e, b)
        nu_e, d_e = occupancy(mdp, e)
        nu_b, _ = occupancy(mdp, b)
        for h in range(3):
            for (s, a) in mdp.pairs(h):
                self.assertLessEqual(nu_e[h][(s, a)], ce * nu_b[h][(s, a)])
                self.assertLessEqual(d_e[h][s] * b[h][s].get(a, F(0)),
                                     ce * nu_b[h][(s, a)])


class TestRealizability(unittest.TestCase):
    def test_linear_mdp_all_policy_dimension_two(self):
        mdp, b, e, phi = linear_mdp(3, F(1, 10))
        self.assertEqual([all_policy_dimension(mdp, h) for h in range(3)],
                         [2, 2, 1])
        for pi in deterministic_policies(mdp):
            for h in range(3):
                self.assertTrue(representable(
                    [phi[h][p] for p in mdp.pairs(h)], q_vector(mdp, pi, h)))

    def test_target_only_counterexample(self):
        mdp, b, e, phi = target_only_counterexample()
        for pi in (b, e):
            for h in range(2):
                self.assertTrue(representable(
                    [phi[h][p] for p in mdp.pairs(h)], q_vector(mdp, pi, h)))
        lam = [{p: F(0) for p in mdp.pairs(0)},
               {p: F(0) for p in mdp.pairs(1)}]
        lam[1][(1, 0)] = F(1)
        rho = replacement_policy(mdp, b, e, lam)
        self.assertEqual(q_vector(mdp, rho, 0),
                         [F(7, 10), F(7, 10), F(1, 2), F(1, 2)])
        self.assertFalse(representable(
            [phi[0][p] for p in mdp.pairs(0)], q_vector(mdp, rho, 0)))
        ce, _ = coverage(mdp, e, b)
        self.assertEqual(ce, 15)  # finite target coverage, still fails

    def test_representation_separation(self):
        u = F(3, 8)
        rng = random.Random(3)
        for m in (3, 4, 6, 8):
            mdp, b, e, phi = representation_separation(m, u)
            ce, _ = coverage(mdp, e, b)
            self.assertEqual(ce, 4)
            self.assertEqual(q_values(mdp, e)[1][0][0], u)
            self.assertEqual(q_values(mdp, b)[1][0][0], u + F(1, 8))
            # explicit theta works for every replacement policy
            for _ in range(20):
                lam = [{p: F(rng.randrange(5), 4) for p in mdp.pairs(h)}
                       for h in range(2)]
                q, _ = q_values(mdp, replacement_policy(mdp, b, e, lam))
                for pair in mdp.pairs(0):
                    self.assertEqual(
                        q[0][pair],
                        phi[0][pair][0] * u + phi[0][pair][1] * (u + 1))
                for pair in mdp.pairs(1):
                    self.assertEqual(
                        q[1][pair], phi[1][pair][0] * u + phi[1][pair][1])
            # all-policy dimension at root at least m (witness rank)
            vecs = []
            for flip in [None] + list(range(1, m + 1)):
                pi = [{0: {1: F(1)}},
                      {s: {(2 if s == flip else 0): F(1)}
                       for s in range(1, m + 1)}]
                vecs.append(q_vector(mdp, pi, 0))
            self.assertGreaterEqual(rank_exact(vecs), m)

    def test_coverage_separation(self):
        u = F(3, 8)
        for p in (F(1, 2), F(1, 4), F(1, 16), F(1, 64)):
            mdp, b, e, phi = coverage_separation(3, p, u)
            ce, _ = coverage(mdp, e, b)
            self.assertEqual(ce, 4)
            self.assertEqual(q_values(mdp, e)[1][0][0], u)
            cmix = coverage_mix_grid(mdp, b, e, [F(0), F(1)])
            self.assertEqual(cmix, 2 / p)
            # all-policy realizable with d=3 (constant values)
            for pi in deterministic_policies(mdp):
                for h in range(3):
                    self.assertTrue(representable(
                        [phi[h][q] for q in mdp.pairs(h)],
                        q_vector(mdp, pi, h)))
        mdp, b, e, phi = coverage_separation(3, F(0), u)
        self.assertEqual(coverage(mdp, e, b)[0], 4)
        self.assertIsNone(coverage_mix_grid(mdp, b, e, [F(0), F(1)]))

    def test_bellman_completeness_fails_coverage_family(self):
        # f2(s,a)=j/m is linear in phi2 (theta=(0,1,0)); its target
        # backup at stage 1 distinguishes (l,0) from (l,1), which share
        # the same phi1 row, so the backup is not linear in phi1.
        m = 3
        mdp, b, e, phi = coverage_separation(m, F(1, 16))
        f2 = {(s, a): F(s - 3, m) for (s, a) in mdp.pairs(2)}
        backup = []
        for (s, a) in mdp.pairs(1):
            val = mdp.r[1][(s, a)] + sum(
                p * sum(e[2][s2].get(a2, F(0)) * f2[(s2, a2)]
                        for a2 in mdp.actions)
                for s2, p in mdp.P[1][(s, a)].items())
            backup.append(val)
        self.assertFalse(representable(
            [phi[1][p] for p in mdp.pairs(1)], backup))
        # ...while every actual policy value is representable (above).


class TestEstimator(unittest.TestCase):
    def test_beta_radius_formula(self):
        expected = 3 + 9 * math.sqrt(6 * math.log(8 * 100 * 9 / 0.05))
        self.assertAlmostEqual(beta_radius(3, 100), expected)

    def test_paper_beta_gives_zero_corrections_mc(self):
        mdp, b, e, phi = linear_mdp(3, F(1, 10))
        res = mc_estimator(mdp, b, e, phi, n=100, reps=60, seed=5,
                           beta_mult=1.0)
        self.assertEqual(res["frac_nonzero_g"], 0.0)
        res0 = mc_estimator(mdp, b, e, phi, n=100, reps=60, seed=5,
                             beta_mult=0.0)
        self.assertEqual(res0["frac_nonzero_g"], 1.0)
        self.assertLess(res0["est"][2], res["est"][2])

    def test_estimator_beats_naive_and_is(self):
        mdp, b, e, phi = linear_mdp(3, F(1, 10))
        res = mc_estimator(mdp, b, e, phi, n=200, reps=120, seed=6,
                           beta_mult=0.01)
        self.assertLess(res["est"][2], res["naive"][2])
        isdr = is_dr_mc(mdp, b, e, n=200, reps=120, seed=6)
        self.assertLess(res["est"][2], isdr["IS"][2])

    def test_exact_distribution_small_n(self):
        mdp, b, e, phi = linear_mdp(2, F(1, 10))
        j_e = q_values(mdp, e)[1][0][0]
        for bm in (1.0, 0.0):
            dist = exact_estimator_distribution(mdp, b, e, phi, 1, bm)
            self.assertEqual(sum(dist.values()), 1)
            mu, var, mse = dist_stats(dist, j_e)
            self.assertLess(mu, j_e)          # biased toward logger
            self.assertGreater(mse, var)      # bias dominates

    def test_fqe_population_exact_on_linear_mdp(self):
        mdp, b, e, phi = linear_mdp(3, F(1, 10))
        j_e = float(q_values(mdp, e)[1][0][0])
        self.assertAlmostEqual(fqe_population(mdp, b, e, phi), j_e,
                               places=9)

    def test_theorem_bound_vacuous_at_practical_n(self):
        # bound at n=10^6 per block still >> H=3 (trivial range)
        self.assertGreater(theorem31_bound(3, 10 ** 6, 16.28, 2), 3)
        n_star = n_for_epsilon(3, 16.28, 2, 0.1)
        self.assertGreater(n_star, 10 ** 10)

    def test_output_clipped_in_range(self):
        mdp, b, e, phi = linear_mdp(3, F(1, 50))
        res = mc_estimator(mdp, b, e, phi, n=5, reps=40, seed=9,
                           beta_mult=0.0)
        self.assertTrue(all(0.0 <= x <= 3.0 for x in res["ests"]))


class TestAlgebra(unittest.TestCase):
    def test_rank_and_solve(self):
        self.assertEqual(rank_exact([[F(1), F(2)], [F(2), F(4)],
                                     [F(0), F(1)]]), 2)
        theta = solve_exact([[F(1), F(0)], [F(0), F(1)], [F(1), F(1)]],
                            [F(3), F(4), F(7)])
        self.assertEqual(theta, [F(3), F(4)])
        self.assertIsNone(solve_exact([[F(1)], [F(1)]], [F(1), F(2)]))

    def test_trajectory_probabilities_sum_one(self):
        mdp, b, e, _ = linear_mdp(3, F(1, 10))
        trajs = trajectories(mdp, b)
        self.assertEqual(sum(p for p, _, _ in trajs), 1)


if __name__ == "__main__":
    unittest.main()
