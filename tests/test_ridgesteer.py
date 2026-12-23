import unittest
from fractions import Fraction as F
from itertools import permutations, product

from ridgesteer.core import (
    LAMBDAS,
    SIGMA,
    V,
    census_directions,
    diag_matrix,
    filter_factors,
    hard_steer,
    manual_steer,
    matched_ratios,
    mat_vec,
    metrics,
    nullspace_basis,
    objective,
    project_onto,
    ridge_steer,
    solve,
)


class TestSolveAndNullspace(unittest.TestCase):
    def test_solve_exact(self):
        a = diag_matrix([4, 1, 0])
        a = tuple(tuple(a[i][j] + (F(1, 2) if i == j else 0) for j in range(3))
                  for i in range(3))
        self.assertEqual(solve(a, V), (F(2, 9), F(2, 3), F(2)))

    def test_solve_singular_raises(self):
        with self.assertRaises(ValueError):
            solve(SIGMA, V)

    def test_nullspace_of_sigma(self):
        self.assertEqual(nullspace_basis(SIGMA), [(F(0), F(0), F(1))])

    def test_nullspace_full_rank_empty(self):
        self.assertEqual(nullspace_basis(diag_matrix([1, 2, 3])), [])

    def test_projection_onto_null(self):
        self.assertEqual(project_onto(nullspace_basis(SIGMA), V), (F(0), F(0), F(1)))


class TestRidge(unittest.TestCase):
    def test_closed_form_standard(self):
        self.assertEqual(ridge_steer(SIGMA, V, F(1, 2)), (F(2, 9), F(2, 3), F(2)))

    def test_first_order_condition(self):
        for lam in LAMBDAS:
            s = ridge_steer(SIGMA, V, lam)
            lhs = tuple(mat_vec(SIGMA, s)[i] + lam * s[i] for i in range(3))
            self.assertEqual(lhs, V)

    def test_objective_value_is_half_gain(self):
        for lam in LAMBDAS:
            s = ridge_steer(SIGMA, V, lam)
            self.assertEqual(objective(SIGMA, V, s, lam), metrics(SIGMA, V, s)[0] / 2)

    def test_optimum_beats_perturbations(self):
        lam = F(1, 2)
        s = ridge_steer(SIGMA, V, lam)
        base = objective(SIGMA, V, s, lam)
        for d in product([F(-1, 4), F(0), F(1, 4)], repeat=3):
            if any(d):
                sp = tuple(s[i] + d[i] for i in range(3))
                self.assertLess(objective(SIGMA, V, sp, lam), base)

    def test_nonpositive_lambda_rejected(self):
        for lam in [F(0), F(-1)]:
            with self.assertRaises(ValueError):
                ridge_steer(SIGMA, V, lam)

    def test_filter_factors(self):
        self.assertEqual(filter_factors([4, 1, 0], F(1, 2)),
                         (F(2, 9), F(2, 3), F(2)))

    def test_ratios_monotone_in_lambda(self):
        ratios = [matched_ratios(SIGMA, V, ridge_steer(SIGMA, V, lam))
                  for lam in LAMBDAS]
        benign = [r[0] for r in ratios]
        worst = [r[1] for r in ratios]
        self.assertEqual(benign, sorted(benign))
        self.assertEqual(worst, sorted(worst, reverse=True))

    def test_large_lambda_approaches_manual_ratios(self):
        rm = matched_ratios(SIGMA, V, manual_steer(V))
        r = matched_ratios(SIGMA, V, ridge_steer(SIGMA, V, F(1024)))
        self.assertLess(r[0], rm[0])
        self.assertGreater(r[1], rm[1])
        self.assertLess(abs(r[0] - rm[0]), F(1, 100))
        self.assertLess(abs(r[1] - rm[1]), F(1, 100))

    def test_small_lambda_approaches_hard_ratios(self):
        rh = matched_ratios(SIGMA, V, hard_steer(SIGMA, V))
        r = matched_ratios(SIGMA, V, ridge_steer(SIGMA, V, F(1, 1024)))
        self.assertGreater(r[0], rh[0])
        self.assertLess(r[1], rh[1])
        self.assertLess(abs(r[1] - rh[1]), F(1, 100))


class TestHardAndManual(unittest.TestCase):
    def test_hard_zero_benign(self):
        self.assertEqual(metrics(SIGMA, V, hard_steer(SIGMA, V))[1], F(0))

    def test_hard_gain_zero_when_v_in_benign_subspace(self):
        v = (F(1), F(1), F(0))
        self.assertIsNone(matched_ratios(SIGMA, v, hard_steer(SIGMA, v)))
        self.assertGreater(metrics(SIGMA, v, ridge_steer(SIGMA, v, F(1, 2)))[0], 0)

    def test_manual_ratios_standard(self):
        self.assertEqual(matched_ratios(SIGMA, V, manual_steer(V)),
                         (F(5, 9), F(1, 3), F(1, 9)))

    def test_scaling_invariance_of_ratios(self):
        s = ridge_steer(SIGMA, V, F(1, 2))
        scaled = tuple(3 * x for x in s)
        self.assertEqual(matched_ratios(SIGMA, V, s),
                         matched_ratios(SIGMA, V, scaled))


class TestCensus(unittest.TestCase):
    def test_census_counts(self):
        vs = census_directions(range(-2, 3))
        self.assertEqual(len(vs), 124)
        for lam in [F(1, 8), F(1, 2), F(2)]:
            ben_win = worst_win = ben_eq = hard_zero = 0
            for v in vs:
                rr = matched_ratios(SIGMA, v, ridge_steer(SIGMA, v, lam))
                rm = matched_ratios(SIGMA, v, manual_steer(v))
                ben_win += rr[0] < rm[0]
                ben_eq += rr[0] == rm[0]
                worst_win += rr[1] < rm[1]
                hard_zero += matched_ratios(SIGMA, v, hard_steer(SIGMA, v)) is None
            self.assertEqual((ben_win, ben_eq, worst_win, hard_zero),
                             (112, 12, 0, 24))

    def test_benign_equality_exactly_axis_aligned(self):
        vs = census_directions(range(-2, 3))
        eq = [v for v in vs
              if matched_ratios(SIGMA, v, ridge_steer(SIGMA, v, F(1, 2)))[0]
              == matched_ratios(SIGMA, v, manual_steer(v))[0]]
        self.assertTrue(all(sum(1 for x in v if x) == 1 for v in eq))
        self.assertEqual(len(eq), 12)

    def test_ridge_worst_beats_hard_when_hard_works(self):
        vs = census_directions(range(-2, 3))
        checked = 0
        for v in vs:
            rh = matched_ratios(SIGMA, v, hard_steer(SIGMA, v))
            if rh is not None and any(v[i] for i in range(2)):
                rr = matched_ratios(SIGMA, v, ridge_steer(SIGMA, v, F(1, 2)))
                self.assertLess(rr[1], rh[1])
                self.assertGreater(rr[0], rh[0])
                checked += 1
        self.assertGreater(checked, 0)


class TestMisestimation(unittest.TestCase):
    def test_worst_permutation_hard_catastrophic(self):
        hat = diag_matrix([0, 1, 4])
        rh = matched_ratios(SIGMA, V, hard_steer(hat, V))
        rr = matched_ratios(SIGMA, V, ridge_steer(hat, V, F(1, 2)))
        self.assertEqual(rh[0], F(4))
        self.assertLess(rr[0], rh[0])

    def test_ridge_benign_beats_hard_when_estimated_null_is_wrong(self):
        # (1,4,0) still has the correct null direction e3, so hard
        # benign distortion stays 0 there; ridge only wins when the
        # estimated null direction is not e3.
        for hat_diag in set(permutations([F(4), F(1), F(0)])):
            if hat_diag[2] == 0:
                continue
            hat = diag_matrix(hat_diag)
            rr = matched_ratios(SIGMA, V, ridge_steer(hat, V, F(1, 2)))
            rh = matched_ratios(SIGMA, V, hard_steer(hat, V))
            self.assertLess(rr[0], rh[0])

    def test_secret_benign_mass_eps(self):
        st = diag_matrix([4, 1, 4])
        rh = matched_ratios(st, V, hard_steer(SIGMA, V))
        re_ = matched_ratios(st, V, ridge_steer(SIGMA, V, F(1, 2)))
        self.assertEqual(rh[0], F(4))
        self.assertLess(re_[0], rh[0])


if __name__ == "__main__":
    unittest.main()
