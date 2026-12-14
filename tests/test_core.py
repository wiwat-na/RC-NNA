"""Unit tests: exact moments vs simulation, decomposition identity, merge
theorem, invariances, degenerate inputs. Run: python -m pytest tests -q"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from ncm import core


def _sim(N, l, B, rng):
    return np.array([core.agreement(N, rng.permutation(l)) for _ in range(B)])


@pytest.mark.parametrize("seed,K,k,dup", [(0, 2, 5, False), (1, 3, 10, False),
                                          (2, 6, 7, False), (3, 4, 5, True),
                                          (4, 10, 20, False)])
def test_exact_moments_vs_simulation(seed, K, k, dup):
    rng = np.random.default_rng(seed)
    n = 150
    X = rng.normal(size=(n, 2))
    if dup:
        X[:30] = X[0]  # many duplicate points / ties
    N = core.knn_index(X, k)
    sizes = rng.multinomial(n - K, np.ones(K) / K) + 1
    l = np.repeat(np.arange(K), sizes)
    E, V = core.exact_moments(N, l)
    s = _sim(N, l, 40000, rng)
    se_mean = s.std() / np.sqrt(len(s))
    assert abs(s.mean() - E) < 5 * se_mean
    # variance: relative error of sample variance ~ sqrt(2/B)
    assert abs(s.var() / V - 1) < 5 * np.sqrt(2 / len(s))


def test_kappa_bounds_and_invariance():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, .1, (50, 2)), rng.normal(5, .1, (50, 2))]
    l = np.r_[np.zeros(50, int), np.ones(50, int)]
    N = core.knn_index(X, 10)
    assert core.kappa_s(N, l)[0] == pytest.approx(1.0)
    # label permutation invariance and scale invariance
    assert core.kappa_s(N, 1 - l)[0] == pytest.approx(1.0)
    N2 = core.knn_index(3.7 * X + 2, 10)
    assert (N2 == N).all()
    # K = 1 undefined
    assert np.isnan(core.kappa_s(N, np.zeros(100, int))[0])


def test_decomposition_identity_and_merge_theorem():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 2))
    N = core.knn_index(X, 10)
    for K in (3, 4, 6):
        l = rng.integers(0, K, 300)
        l[:K] = np.arange(K)
        kap = core.kappa_s(N, l)[0]
        rho, w = core.pairwise_decomposition(N, l)
        iu = np.triu_indices(K, 1)
        assert kap == pytest.approx(1 - (w[iu] * rho[iu]).sum())
        rbar = 1 - kap
        for a, b in zip(*iu):
            lm = l.copy(); lm[lm == b] = a
            km = core.kappa_s(N, lm)[0]
            if rho[a, b] > rbar + 1e-12:
                assert km > kap
            elif rho[a, b] < rbar - 1e-12:
                assert km < kap


def test_noise_to_singletons():
    l = core.clean_labels(np.array([0, 0, -1, 1, -1]))
    assert len(np.unique(l)) == 4


def test_combined_rule():
    kb = [0.95, 0.99, 0.5]
    g = [0.3, 0.1, 0.9]
    assert core.combined_rule(kb, g, 0.9) == 0


# ---- added for revision (R04, R05, R12) ----
import itertools


def multiset_permutations(items):
    return sorted(set(itertools.permutations(items)))


@pytest.mark.parametrize("seed,sizes,k,dup", [(0, (3, 3, 2), 2, False), (1, (4, 2, 1), 3, True),
                                              (2, (2, 2, 2, 2), 1, False), (3, (5, 3), 4, True)])
def test_exact_moments_exhaustive(seed, sizes, k, dup):
    """Theorem 2 checked by full enumeration of all distinct labelings
    (small n), including ties (duplicated points) and unequal sizes."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    X = rng.normal(size=(n, 2))
    if dup:
        X[1] = X[0]; X[3] = X[2]
    N = core.knn_index(X, k)
    l0 = np.repeat(np.arange(len(sizes)), sizes)
    vals = np.array([core.agreement(N, np.array(p)) for p in multiset_permutations(list(l0))])
    E, V = core.exact_moments(N, l0)
    assert vals.mean() == pytest.approx(E, abs=1e-12)
    assert vals.var() == pytest.approx(V, abs=1e-12)


def test_rotation_invariance_only_after_preprocessing():
    """Theorem 1 holds for the graph in the fixed preprocessed space; a
    rotation applied BEFORE feature-wise z-scoring can change the graph."""
    from ncm.data import preprocess
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 2)) * [1, 5]
    th = 0.7; Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    l = (X[:, 0] > 0).astype(int)
    Z = preprocess(X)
    k_after = core.kappa_s(core.knn_index(Z @ Q.T * 3 + 1, 10), l)[0]
    assert k_after == pytest.approx(core.kappa_s(core.knn_index(Z, 10), l)[0])
    k_before = core.kappa_s(core.knn_index(preprocess(X @ Q.T), 10), l)[0]
    assert k_before != pytest.approx(core.kappa_s(core.knn_index(Z, 10), l)[0])


def test_edge_cases_selection():
    """R12: no eligible candidate / all invalid -> K=1; ties -> lowest index."""
    kbar = np.array([np.nan, np.nan]); gam = np.array([np.nan, np.nan])
    from ncm.analysis import select_nc
    # combined rule with negative max kappa: eligibility uses tau*max, which
    # would exclude the max itself; the rule must still return a candidate
    kb = np.array([-0.2, -0.1, -0.3]); g = np.array([0.1, 0.05, 0.2])
    s = core.combined_rule(kb, g, 0.95)
    assert s in (0, 1, 2) and np.isfinite(g[s])
    # ties in gamma -> first index
    assert core.combined_rule(np.array([1., 1.]), np.array([.3, .3]), .95) == 0


# ---- added for revision 2 (R04, R05): permutation equivariance of the pool ----
def _fake_pool(rng, R=6, C=12, S=4, n=100):
    """Random pool with invalid candidates (K<2 non-noise clusters, including
    one cluster plus noise with a non-zero kappa), only-noise runs, failed
    runs and ties; every member is stored in the same way.  Keff = number of
    non-noise clusters; failed runs have kappa NaN."""
    kap = rng.uniform(0.2, 0.9, (R + 1, C, S)).round(2)        # rounding -> ties
    Keff = rng.integers(2, 8, (R + 1, C))
    Keff[rng.random((R + 1, C)) < 0.15] = 1                  # one cluster (+ maybe noise: kappa kept)
    Keff[rng.random((R + 1, C)) < 0.05] = 0                  # only noise
    kap[(Keff == 0)] = 0.0
    kap[rng.random((R + 1, C)) < 0.10] = np.nan              # failed run
    Keff[np.isnan(kap).any(2)] = 0
    return kap, Keff, n


def _res_from(kap, Keff, n, order):
    k, K = kap[order], Keff[order]
    obs = k[0].copy(); obs[K[0] < 2] = np.nan     # how the runner stores the observed member
    return dict(n=n, scales=(5, 10, 20, 40), kap=obs, kap_all=k[0], ok=K[0] >= 2, Keff=K[0],
                ref={"uniform": dict(kap=k[1:], Keff=K[1:])})


def test_pool_permutation_equivariance_exhaustive_small():
    from ncm.analysis import pool_scores
    rng = np.random.default_rng(11)
    for rep in range(20):
        kap, Keff, n = _fake_pool(rng, R=3, C=8)
        base, _, _ = pool_scores(_res_from(kap, Keff, n, np.arange(4)))
        for perm in itertools.permutations(range(4)):
            T, _, _ = pool_scores(_res_from(kap, Keff, n, np.array(perm)))
            assert np.array_equal(T, base[list(perm)])


def test_pool_permutation_equivariance_random_large():
    from ncm.analysis import pool_scores, rank_pvalue
    rng = np.random.default_rng(12)
    kap, Keff, n = _fake_pool(rng, R=50, C=92)
    base, _, _ = pool_scores(_res_from(kap, Keff, n, np.arange(51)))
    for _ in range(50):
        perm = rng.permutation(51)
        T, _, _ = pool_scores(_res_from(kap, Keff, n, perm))
        assert np.array_equal(T, base[perm])
    # designating another member as 'observed' gives that member's p-value
    for j in (1, 7, 50):
        order = np.r_[j, np.delete(np.arange(51), j)]
        T, _, _ = pool_scores(_res_from(kap, Keff, n, order))
        assert rank_pvalue(T) == (np.sum(np.delete(base, j) >= base[j]) + 1) / 51


def test_pool_edge_cases():
    from ncm.analysis import pool_scores, select_nc
    rng = np.random.default_rng(13)
    kap, Keff, n = _fake_pool(rng, R=5, C=6)
    Keff[0] = 1; kap[0] = 0.0                       # observed: every candidate one cluster
    r = _res_from(kap, Keff, n, np.arange(6))
    assert select_nc(r)[0] == -1 and select_nc(r)[1] == 1.0
    kap, Keff, n = _fake_pool(rng, R=5, C=6)
    Keff[1:, 2] = 0; kap[1:, 2] = np.nan            # candidate 2 failed on every reference
    T, s, gam = pool_scores(_res_from(kap, Keff, n, np.arange(6)))
    assert np.isnan(gam[0, 2])                      # R_c = 0 -> ineligible


def test_pool_one_cluster_plus_noise_is_invalid_everywhere():
    """A run with one non-noise cluster plus noise has a well-defined, often
    large kappa after noise -> singletons; it must be invalid (and count as
    kappa 0 in the reference mean) on every member alike."""
    from ncm.analysis import pool_arrays
    rng = np.random.default_rng(14)
    kap, Keff, n = _fake_pool(rng, R=4, C=5)
    kap[:, 3] = 0.5; Keff[:, 3] = 1
    P, V = pool_arrays(_res_from(kap, Keff, n, np.arange(5)))
    assert not V[:, 3].any() and np.all(P[:, 3] == 0)


# ---- added for revision 3 (A03, C01-C02): end-to-end equivariance and edge cases ----
def _pipeline_member(Z, specs, seed, scales=(5, 10, 20, 40)):
    """Everything the procedure computes for one pool member, from raw data."""
    from ncm import candidates as C, runner
    Zs = (Z - Z.mean(0)) / Z.std(0)
    N = core.knn_index(Zs, max(scales))
    L = C.run_grid(Zs, N, specs, seed=seed)
    kap = np.array([runner._kprof(N, l, scales) for l in L])
    K = np.array([C.n_clusters(l) if l is not None else 0 for l in L])
    return kap, K


def _scores_from_members(M, order, scales=(5, 10, 20, 40)):
    from ncm.analysis import pool_scores
    kap = np.array([M[i][0] for i in order]); K = np.array([M[i][1] for i in order])
    res = dict(n=len(kap), scales=scales, kap=np.where((K[0] >= 2)[:, None], kap[0], np.nan),
               kap_all=kap[0], ok=K[0] >= 2, Keff=K[0], ref={"uniform": dict(kap=kap[1:], Keff=K[1:])})
    return pool_scores(res)[0]


def test_pool_equivariance_end_to_end():
    """Raw data -> candidates -> kappa -> T, for every order of a pool with a
    structured member, uniform members, a failing candidate (K > n),
    density candidates that return one cluster plus noise or only noise."""
    rng = np.random.default_rng(21)
    n = 80
    X0 = np.r_[rng.normal(0, .3, (40, 2)), rng.normal(3, .3, (40, 2))]
    members = [X0] + [rng.uniform(-1, 4, (n, 2)) for _ in range(3)]
    specs = [{"algo": "kmeans", "K": 2}, {"algo": "kmeans", "K": 3}, {"algo": "ward", "K": 4},
             {"algo": "kmeans", "K": 500},                         # fails (K > n)
             {"algo": "dbscan", "eps": 0.0, "q": 0.5}, {"algo": "dbscan", "eps": 0.0, "q": 0.97},
             {"algo": "hdbscan", "mcs": 40}]
    M = [_pipeline_member(Z, specs, seed=3) for Z in members]
    assert any((m[1] == 0).any() for m in M)                      # a failed/only-noise run occurs
    base = _scores_from_members(M, [0, 1, 2, 3])
    for perm in itertools.permutations(range(4)):
        T = _scores_from_members(M, list(perm))
        assert np.array_equal(T, base[list(perm)])
    # recomputing every member from raw data in another order gives identical values
    M2 = [_pipeline_member(members[i], specs, seed=3) for i in (2, 0, 3, 1)]
    T2 = _scores_from_members(M2, [0, 1, 2, 3])
    assert np.array_equal(T2, base[[2, 0, 3, 1]])


def test_all_invalid_pool_and_empty_scale_set():
    from ncm.analysis import pool_scores, select_nc
    # every run on every member has fewer than two non-noise clusters
    kap = np.zeros((4, 5, 4)); K = np.ones((4, 5), int)
    res = dict(n=50, scales=(5, 10, 20, 40), kap=np.full((5, 4), np.nan), kap_all=kap[0], ok=K[0] >= 2,
               Keff=K[0], ref={"uniform": dict(kap=kap[1:], Keff=K[1:])})
    T, s, _ = pool_scores(res)
    assert s == -1 and np.all(T == -np.inf)
    assert select_nc(res)[:2] == (-1, 1.0)
    # n <= 5: no scale k < n, so S is empty and nothing can be scored (no division by zero)
    res2 = dict(res, scales=(), kap=np.zeros((5, 0)), kap_all=np.zeros((5, 0)),
                ref={"uniform": dict(kap=np.zeros((3, 5, 0)), Keff=np.full((3, 5), 2))})
    with np.errstate(all="raise"):
        assert select_nc(res2, scales=())[:2] == (-1, 1.0)


def test_no_successful_reference_makes_candidate_ineligible():
    from ncm.analysis import gamma_pool
    kap = np.full((3, 2, 4), 0.5); K = np.full((3, 2), 3)
    kap[1:, 1] = np.nan; K[1:, 1] = 0                             # candidate 1 failed on all references
    res = dict(n=50, scales=(5, 10, 20, 40), kap=kap[0], kap_all=kap[0], ok=K[0] >= 2, Keff=K[0],
               ref={"uniform": dict(kap=kap[1:], Keff=K[1:])})
    _, gam = gamma_pool(res)
    assert np.isfinite(gam[0, 0]) and np.isnan(gam[0, 1])
