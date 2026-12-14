"""Round-4 audit tests (A01): the production scoring map (ncm.analysis) agrees
with an independent loop-based re-implementation written from the manuscript
(experiments/audit_r4.py, exactly rounded sums) on pools with failed runs,
runs with fewer than two non-noise clusters, all-failed candidates, members
without eligible candidates (T = -inf), tied Gamma among candidates and tied
T among members; scores are permutation-equivariant and decisions do not
depend on the order of the reference members; the known-null references do
not depend on the observed data."""
import sys, os, itertools
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import numpy as np
import pytest
from ncm import analysis as A, core, data as D
import audit_r4 as AU


def _pool(rng, R, C, S=4, tie_frac=0.0):
    kap = rng.uniform(-0.1, 0.9, (R + 1, C, S)).round(2)     # rounding -> ties in kappa and Gamma
    K = rng.integers(2, 8, (R + 1, C))
    K[rng.random((R + 1, C)) < 0.15] = 1                     # one cluster (plus noise: kappa kept, must be ignored)
    K[rng.random((R + 1, C)) < 0.05] = 0                     # only noise
    kap[rng.random((R + 1, C)) < 0.10] = np.nan              # failed runs
    K[np.isnan(kap).any(2)] = 0
    if tie_frac:                                             # duplicate members -> tied T
        for j in range(1, R + 1):
            if rng.random() < tie_frac:
                kap[j], K[j] = kap[0], K[0]
    return kap, K


def _prod(kap, K, order=None):
    order = np.arange(len(kap)) if order is None else order
    r = AU._res_from_pool(kap, K, order)
    T, _, _ = A.pool_scores(r)
    return T, A.select_nc(r, return_parts=True)


@pytest.mark.parametrize("seed", range(40))
def test_production_equals_reference_implementation(seed):
    rng = np.random.default_rng(100 + seed)
    kap, K = _pool(rng, R=int(rng.integers(3, 30)), C=int(rng.integers(2, 20)), tie_frac=0.2 * (seed % 2))
    if seed % 5 == 0:
        kap[1:, 0] = np.nan; K[1:, 0] = 0                    # candidate failed on every other member
    if seed % 7 == 0:
        K[0] = 1                                             # observed member: nothing valid -> T0 = -inf
    T, d = _prod(kap, K)
    Tr, sr, _ = AU.ref_scores(kap, K)
    assert np.array_equal(np.isfinite(T), np.isfinite(Tr))
    assert np.allclose(T[np.isfinite(T)], Tr[np.isfinite(Tr)], atol=1e-12, rtol=0)
    dr = AU.ref_decision(Tr, sr)
    assert d[0] == dr[0] and d[1] == dr[1]


@pytest.mark.parametrize("seed", range(10))
def test_equivariance_and_reference_reorder_with_ties(seed):
    rng = np.random.default_rng(200 + seed)
    kap, K = _pool(rng, R=50, C=92, tie_frac=0.3)
    T, d = _prod(kap, K)
    assert len(np.unique(T)) < len(T)                        # tied members present
    for _ in range(20):
        perm = rng.permutation(51)
        Tp, _ = _prod(kap, K, perm)
        assert np.array_equal(Tp, T[perm])
        pr = np.r_[0, 1 + rng.permutation(50)]
        _, dp = _prod(kap, K, pr)
        assert dp[0] == d[0] and dp[1] == d[1] and dp[3] == d[3]


def test_tied_T_count_against_rejection():
    # every reference identical to the observed member -> T_j = T_0 for all j -> p = 1
    rng = np.random.default_rng(3)
    kap, K = _pool(rng, R=50, C=10)
    kap[:] = kap[0]; K[:] = K[0]
    K[0, 0] = 3; kap[:, 0] = np.where(np.isnan(kap[:, 0]), 0.5, kap[:, 0]); K[:, 0] = 3
    T, d = _prod(kap, K)
    assert np.all(T == T[0]) and d[1] == 1.0 and d[0] == -1


def test_tied_gamma_lowest_index_and_threshold():
    # two candidates with identical kappa on every member -> identical Gamma -> lowest index
    kap = np.full((6, 3, 4), 0.2); K = np.full((6, 3), 3)
    kap[0, :2] = 0.8                                          # observed: candidates 0 and 1 tied, 2 worse
    T, d = _prod(kap, K)
    Tr, sr, _ = AU.ref_scores(kap, K)
    assert sr[0] == 0 and A.combined_rule(*[x[0] for x in A.gamma_pool(AU._res_from_pool(kap, K, np.arange(6)))], 0.95) == 0


def test_minus_inf_members_rank_below_finite_T0():
    kap = np.full((5, 2, 4), 0.3); K = np.full((5, 2), 3)
    kap[0] = 0.9
    K[1:3] = 1                                               # members 1, 2 have no valid candidate
    T, d = _prod(kap, K)
    assert np.all(T[1:3] == -np.inf) and np.isfinite(T[0])
    assert d[1] == 1 / 5                                     # no other member reaches T_0


def test_failed_versus_one_cluster_runs_enter_reference_mean_differently():
    # failed runs are excluded from the reference mean, successful K<2 runs enter with kappa 0
    kap = np.full((4, 1, 4), 0.6); K = np.full((4, 1), 3)
    kap[0] = 0.9
    a = kap.copy(); Ka = K.copy(); a[3] = np.nan; Ka[3] = 0          # member 3 failed
    b = kap.copy(); Kb = K.copy(); b[3] = 0.7; Kb[3] = 1             # member 3 one cluster (+noise)
    ga = A.gamma_pool(AU._res_from_pool(a, Ka, np.arange(4)))[1][0, 0]
    gb = A.gamma_pool(AU._res_from_pool(b, Kb, np.arange(4)))[1][0, 0]
    assert np.isclose(ga, 0.9 - 0.6) and np.isclose(gb, 0.9 - (0.6 + 0.6 + 0.0) / 3)


def test_floating_point_sum_independent_of_order():
    # values whose naive left-to-right sum depends on the order
    rng = np.random.default_rng(5)
    kap = np.full((51, 1, 4), 0.0); K = np.full((51, 1), 3)
    kap[1:, 0, :] = rng.choice([1e-16, 0.1, 0.7, 1 - 1e-16], (50, 4))
    kap[0] = 0.5
    T, _ = _prod(kap, K)
    for _ in range(50):
        perm = rng.permutation(51)
        Tp, _ = _prod(kap, K, perm)
        assert np.array_equal(Tp, T[perm])


def test_known_null_references_do_not_depend_on_observed_data():
    sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
    import calibration as CAL
    for cell in range(len(CAL.NULLS)):
        Z1 = D.preprocess(CAL.gen_null(CAL.NULLS[cell], np.random.default_rng(123)))
        Z2 = D.preprocess(CAL.gen_null(CAL.NULLS[cell], np.random.default_rng(123)))
        assert np.array_equal(Z1, Z2)
    import inspect
    src = inspect.getsource(CAL.run_one)
    # the known-null branch draws each reference from the null model with its own generator, never from X
    assert 'Z = D.preprocess(gen_null(NULLS[cell], rr))' in src and "rr = np.random.default_rng(seed + 500_000)" in src
