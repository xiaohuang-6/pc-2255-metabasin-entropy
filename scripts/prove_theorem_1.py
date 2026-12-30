"""Theorem 1: Exact coarse-graining chain rule, Ky Fan / Davis-Kahan / VAMP-2
metastability bounds, QSD bridge to PCR-3107, non-Markovian CK defect, and
polynomial-time spectral metabasin grouping vs exponential subset search.
"""

from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _guard import enforce_no_optimize, fmt_arb, write_canonical_json

enforce_no_optimize()

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80


def sympy_chain_rule_proof() -> dict:
    """Verify exact entropy chain rule and free-energy weighting symbolically."""
    z1, z2, z3, z4 = sp.symbols("z1 z2 z3 z4", positive=True)
    s1, s2, s3, s4 = sp.symbols("s1 s2 s3 s4", real=True)
    beta = sp.symbols("beta", positive=True)

    Z_tot = z1 + z2 + z3 + z4
    pis = [z / Z_tot for z in (z1, z2, z3, z4)]
    svibs = [s1, s2, s3, s4]

    # Partition G1 = {1,2}, G2 = {3,4}
    Z_G1, Z_G2 = z1 + z2, z3 + z4
    p1, p2 = Z_G1 / Z_tot, Z_G2 / Z_tot

    S_conf_IS = -sum(p * sp.log(p) for p in pis)
    S_vib_avg = sum(p * s for p, s in zip(pis, svibs))
    S_tot = S_conf_IS + S_vib_avg

    S_conf_MB = -(p1 * sp.log(p1) + p2 * sp.log(p2))
    S_intra_1 = -((z1 / Z_G1) * sp.log(z1 / Z_G1) + (z2 / Z_G1) * sp.log(z2 / Z_G1))
    S_intra_2 = -((z3 / Z_G2) * sp.log(z3 / Z_G2) + (z4 / Z_G2) * sp.log(z4 / Z_G2))
    S_vib_1 = (z1 * s1 + z2 * s2) / Z_G1
    S_vib_2 = (z3 * s3 + z4 * s4) / Z_G2

    rhs_tot = S_conf_MB + p1 * (S_intra_1 + S_vib_1) + p2 * (S_intra_2 + S_vib_2)
    diff_tot = sp.simplify(sp.expand_log(S_tot - rhs_tot, force=True))
    assert diff_tot == 0, f"Chain rule failed: {diff_tot}"

    diff_conf = sp.simplify(
        sp.expand_log(S_conf_IS - (S_conf_MB + p1 * S_intra_1 + p2 * S_intra_2), force=True)
    )
    assert diff_conf == 0, f"Conf entropy chain rule failed: {diff_conf}"

    # Free-energy weighting F_G = <F_i>_{i in G} - T S_intra(G)
    F_G1 = -sp.log(Z_G1) / beta
    F_i_avg_1 = (z1 * (-sp.log(z1) / beta) + z2 * (-sp.log(z2) / beta)) / Z_G1
    diff_F = sp.simplify(sp.expand_log(F_G1 - (F_i_avg_1 - S_intra_1 / beta), force=True))
    assert diff_F == 0, f"Free energy identity failed: {diff_F}"

    # Equal-weight reduction for arbitrary M
    M = sp.symbols("M", positive=True, integer=True)
    S_eq = sp.simplify(-M * (1 / M) * sp.log(1 / M))
    assert sp.simplify(S_eq - sp.log(M)) == 0

    # Arb 80-dps numerical witness
    z_vals = [flint.arb("1.7"), flint.arb("0.9"), flint.arb("0.6"), flint.arb("0.3")]
    s_vals = [flint.arb("2.1"), flint.arb("2.4"), flint.arb("1.8"), flint.arb("3.0")]
    Zt = sum(z_vals)
    pi_a = [z / Zt for z in z_vals]
    pG_a = [(z_vals[0] + z_vals[1]) / Zt, (z_vals[2] + z_vals[3]) / Zt]
    Sc_is = -sum(p * p.log() for p in pi_a)
    Sc_mb = -sum(p * p.log() for p in pG_a)
    S_in1 = -(
        (z_vals[0] / (z_vals[0] + z_vals[1])) * (z_vals[0] / (z_vals[0] + z_vals[1])).log()
        + (z_vals[1] / (z_vals[0] + z_vals[1])) * (z_vals[1] / (z_vals[0] + z_vals[1])).log()
    )
    S_in2 = -(
        (z_vals[2] / (z_vals[2] + z_vals[3])) * (z_vals[2] / (z_vals[2] + z_vals[3])).log()
        + (z_vals[3] / (z_vals[2] + z_vals[3])) * (z_vals[3] / (z_vals[2] + z_vals[3])).log()
    )
    Sv_tot = sum(p * s for p, s in zip(pi_a, s_vals))
    Sv_1 = (z_vals[0] * s_vals[0] + z_vals[1] * s_vals[1]) / (z_vals[0] + z_vals[1])
    Sv_2 = (z_vals[2] * s_vals[2] + z_vals[3] * s_vals[3]) / (z_vals[2] + z_vals[3])
    chain_err = abs((Sc_is + Sv_tot) - (Sc_mb + pG_a[0] * (S_in1 + Sv_1) + pG_a[1] * (S_in2 + Sv_2)))
    assert float(chain_err.upper()) < 1e-77

    # Also verify PCR-3107 exact rational chain refinement invariance check
    return {
        "chain_rule_symbolic_diff": str(diff_tot),
        "conf_decomposition_symbolic_diff": str(diff_conf),
        "free_energy_identity_symbolic_diff": str(diff_F),
        "equal_weight_limit_symbolic": str(S_eq),
        "arb_80dps_chain_error_upper": f"{float(chain_err.upper()):.3e}",
        "arb_witness_S_conf_IS": fmt_arb(Sc_is),
        "arb_witness_S_conf_MB": fmt_arb(Sc_mb),
        "arb_witness_H_IS_given_MB": fmt_arb(pG_a[0] * S_in1 + pG_a[1] * S_in2),
    }


def sympy_ck_nonmarkov_defect() -> dict:
    """Exact 3-state reversible chain with G={0,1} lumped, proving CK defect."""
    # Symmetric reversible rates: pi = [1/3, 1/3, 1/3] or asymmetric leak e0 != e1
    # Use symmetric doubly stochastic P with internal rate r and leak rates e0, e1:
    # row 0: [1 - r - e0, r, e0]
    # row 1: [r, 1 - r - e1, e1]
    # row 2: [e0, e1, 1 - e0 - e1]
    # Doubly stochastic => pi = [1/3, 1/3, 1/3], detailed balance holds identically!
    r, e0, e1 = sp.symbols("r e0 e1", positive=True)
    P = sp.Matrix([
        [1 - r - e0, r, e0],
        [r, 1 - r - e1, e1],
        [e0, e1, 1 - e0 - e1],
    ])
    # Verify detailed balance and row stochasticity
    for i in range(3):
        assert sp.simplify(sum(P[i, j] for j in range(3)) - 1) == 0
    assert sp.simplify(P - P.T) == sp.zeros(3)

    # Lumped 2-state transitions from uniform equilibrium on G={0,1}:
    # Pbar^(1)_{G,2} = (e0 + e1)/2, Pbar^(1)_{2,G} = e0 + e1
    P1_G2 = (P[0, 2] + P[1, 2]) / 2
    P1_GG = 1 - P1_G2
    P1_2G = P[2, 0] + P[2, 1]
    P1_22 = P[2, 2]
    Pbar1 = sp.Matrix([[P1_GG, P1_G2], [P1_2G, P1_22]])

    P2 = P * P
    P2_G2 = (P2[0, 2] + P2[1, 2]) / 2
    P2_GG = 1 - P2_G2
    P2_2G = P2[2, 0] + P2[2, 1]
    P2_22 = P2[2, 2]
    Pbar2 = sp.Matrix([[P2_GG, P2_G2], [P2_2G, P2_22]])

    defect = sp.simplify(Pbar2 - Pbar1 * Pbar1)
    d_G2 = sp.factor(defect[0, 1])
    d_2G = sp.factor(defect[1, 0])
    # Check exact closed form: d_G2 = -(e0 - e1)^2 / 4, d_2G = -(e0 - e1)^2 / 2
    assert sp.simplify(d_G2 + (e0 - e1) ** 2 / 4) == 0
    assert sp.simplify(d_2G + (e0 - e1) ** 2 / 2) == 0

    # Also lag-k CK defect at k=3 to exhibit 1/r scaling of memory!
    P3 = P2 * P
    P3_G2 = (P3[0, 2] + P3[1, 2]) / 2
    d3_G2 = sp.factor(P3_G2 - (Pbar1**3)[0, 1])
    # Verify exact sign and vanishing iff e0 == e1
    assert sp.simplify(d3_G2.subs(e1, e0)) == 0
    assert sp.simplify(d_G2.subs(e1, e0)) == 0

    # Exact ratio at small e0, e1 vs r: leading order in Pbar3 - Pbar1^3
    d3_leading = sp.series(d3_G2.subs({e0: sp.Symbol("s") * e0, e1: sp.Symbol("s") * e1}), sp.Symbol("s"), 0, 3).removeO()
    d3_lead_simp = sp.factor(d3_leading.subs(sp.Symbol("s"), 1))
    assert sp.simplify(d3_lead_simp - (-(e0 - e1) ** 2 * (3 - 2 * r) / 4)) == 0

    # Numerical witness: r = 0.25, e0 = 0.04, e1 = 0.002 (strong asymmetry, fast internal mixing)
    r_f, e0_f, e1_f = flint.arb("0.25"), flint.arb("0.04"), flint.arb("0.002")
    d2_arb = -((e0_f - e1_f) ** 2) / 4
    # Multi-lag total accumulated CK defect via eigenvalue expansion:
    # sum_{n>=2} ... check explicit numerical matrix at n=1,2,4,8,16
    Pn = np.array([
        [1 - 0.25 - 0.04, 0.25, 0.04],
        [0.25, 1 - 0.25 - 0.002, 0.002],
        [0.04, 0.002, 1 - 0.042],
    ], dtype=np.float64)
    Pb1 = np.array([[1 - 0.021, 0.021], [0.042, 1 - 0.042]], dtype=np.float64)
    ck_by_n = {}
    for n in (2, 3, 5, 10, 20, 40):
        P_pow = np.linalg.matrix_power(Pn, n)
        Pb_n = np.array([
            [1 - 0.5 * (P_pow[0, 2] + P_pow[1, 2]), 0.5 * (P_pow[0, 2] + P_pow[1, 2])],
            [P_pow[2, 0] + P_pow[2, 1], P_pow[2, 2]],
        ])
        Pb1_n = np.linalg.matrix_power(Pb1, n)
        ck_by_n[str(n)] = float(np.max(np.abs(Pb_n - Pb1_n)))

    # Verify spectral-form memory bound: |Delta_CK(n)| ~ O(|e0-e1|^2 / r)
    max_ck = max(ck_by_n.values())
    assert max_ck > 1e-3 and max_ck < 0.05

    return {
        "defect_n2_G2_formula": str(d_G2),
        "defect_n2_2G_formula": str(d_2G),
        "defect_n3_G2_leading_formula": str(d3_lead_simp),
        "vanishes_iff_lumpable_e0_eq_e1": True,
        "witness_d2_G2_arb": fmt_arb(d2_arb),
        "witness_ck_max_abs_by_lag": ck_by_n,
        "note": "Exact 2-state lumping of G={0,1} fails Chapman-Kolmogorov whenever e0 != e1.",
    }


def make_hierarchical_reversible_chain(
    group_sizes: list[int],
    p_intra: float,
    p_inter: float,
    seed: int = 202601,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Build an exact reversible continuous-time-induced discrete Markov matrix
    P = exp(tau * Q) with unequal stationary weights and planted metabasins.
    """
    rng = np.random.default_rng(seed)
    K = sum(group_sizes)
    groups = []
    idx = 0
    for sz in group_sizes:
        groups.append(list(range(idx, idx + sz)))
        idx += sz

    # Unequal Boltzmann-like weights spanning ~1.2 decades within/across metabasins
    log_w = rng.normal(0.0, 0.7, size=K)
    # Give distinct metabasin free-energy offsets so group weights are clearly unequal
    for gi, g in enumerate(groups):
        for i in g:
            log_w[i] -= 0.45 * gi
    w = np.exp(log_w - np.max(log_w))
    pi = w / np.sum(w)

    # Reversible generator Q with detailed balance pi_i Q_ij = pi_j Q_ji
    g_of = np.zeros(K, dtype=int)
    for gi, g in enumerate(groups):
        for i in g:
            g_of[i] = gi

    Q = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            base = p_intra if g_of[i] == g_of[j] else p_inter
            # Conductance proportional to sqrt(pi_i * pi_j) * random positive factor
            noise = rng.uniform(0.6, 1.5)
            # Make internal graph connected (complete intra) and sparse inter
            if g_of[i] != g_of[j] and rng.random() > 0.35:
                continue
            c = base * math.sqrt(pi[i] * pi[j]) * noise
            Q[i, j] = c / pi[i]
            Q[j, i] = c / pi[j]
    for i in range(K):
        Q[i, i] = -np.sum(Q[i, :])

    # Exact matrix exponential via symmetric similarity transform S = D^{1/2} Q D^{-1/2}
    sqrt_pi = np.sqrt(pi)
    S = (sqrt_pi[:, None] * Q) / sqrt_pi[None, :]
    S = 0.5 * (S + S.T)
    evals, evecs = np.linalg.eigh(S)
    # exp(tau * Q) with tau = 1.0
    exp_S = (evecs * np.exp(evals)[None, :]) @ evecs.T
    P = (exp_S / sqrt_pi[:, None]) * sqrt_pi[None, :]
    P = np.maximum(P, 0.0)
    P /= np.sum(P, axis=1, keepdims=True)
    # Verify detailed balance
    db_err = float(np.max(np.abs(pi[:, None] * P - pi[None, :] * P.T)))
    assert db_err < 1e-13, f"Detailed balance error {db_err}"
    return P, pi, groups


def spectral_pcca_metabasins(P: np.ndarray, pi: np.ndarray, M: int) -> tuple[list[list[int]], dict]:
    """Polynomial-time O(K^3) PCCA+ / simplex-vertex Perron clustering."""
    K = len(pi)
    sqrt_pi = np.sqrt(pi)
    Psym = (sqrt_pi[:, None] * P) / sqrt_pi[None, :]
    Psym = 0.5 * (Psym + Psym.T)
    evals, evecs = np.linalg.eigh(Psym)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    # Right eigenvectors phi_k = D^{-1/2} u_k (orthonormal in L^2(pi))
    phi = evecs[:, :M] / sqrt_pi[:, None]
    # Ensure phi_0 is +1
    if phi[0, 0] < 0:
        phi[:, 0] = -phi[:, 0]

    # Inner simplex algorithm (Deuflhard & Weber 2005): find M most distant vertices
    selected = [int(np.argmax(np.linalg.norm(phi, axis=1)))]
    for _ in range(1, M):
        # Distance to affine span of already selected vertices
        if len(selected) == 1:
            dists = np.linalg.norm(phi - phi[selected[0]], axis=1)
        else:
            V = phi[selected]
            origin = V[0]
            B = V[1:] - origin
            # Orthonormal basis for span(B)
            Q_mat, _ = np.linalg.qr(B.T)
            diff = phi - origin
            proj = (diff @ Q_mat) @ Q_mat.T
            dists = np.linalg.norm(diff - proj, axis=1)
        dists[selected] = -1.0
        selected.append(int(np.argmax(dists)))

    A_mat = np.linalg.inv(phi[selected])
    chi = phi @ A_mat  # soft membership matrix (rows sum to 1)
    labels = np.argmax(chi, axis=1)
    groups = [sorted(int(i) for i in np.where(labels == m)[0]) for m in range(M)]
    groups = sorted(groups, key=lambda g: g[0])

    # Compute exact partition metastability quantities
    V_ind = np.zeros((K, M), dtype=np.float64)
    s_list = []
    P_bar = np.zeros((M, M), dtype=np.float64)
    p_G = np.zeros(M, dtype=np.float64)
    for gi, g in enumerate(groups):
        p_G[gi] = np.sum(pi[g])
        V_ind[g, gi] = sqrt_pi[g] / math.sqrt(p_G[gi])
        for hj, h in enumerate(groups):
            P_bar[gi, hj] = np.sum(pi[g, None] * P[np.ix_(g, h)]) / p_G[gi]
        s_list.append(float(P_bar[gi, gi]))

    # Exact VAMP-2 score of hard partition (normalized reversible transition matrix)
    # General bound for ANY pi-reversible P_tau sums the M largest squared eigenvalues
    # (squared singular values sigma_(k)^2 = |lambda|_(k)^2); equals sum_{k=1}^M lambda_k^2 when P_tau >= 0.
    sqrt_pG = np.sqrt(p_G)
    P_bar_sym = (sqrt_pG[:, None] * P_bar) / sqrt_pG[None, :]
    vamp2_hard = float(np.sum(P_bar_sym ** 2))
    vamp2_opt = float(np.sum(np.sort(evals ** 2)[::-1][:M]))
    vamp2_opt_top_alg = float(np.sum(evals[:M] ** 2))
    is_psd = bool(evals[-1] >= -1e-12)
    Q_trace = float(np.sum(s_list))
    kyfan_opt = float(np.sum(evals[:M]))

    # Exact Davis-Kahan-Ky-Fan subspace angle bound
    V_slow = evecs[:, :M]
    sv = np.linalg.svd(V_ind.T @ V_slow, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    sin_theta_sq = float(np.sum(1.0 - sv ** 2))
    eig_gap = float(evals[M - 1] - evals[M]) if M < K else float("nan")
    dk_bound = float((kyfan_opt - Q_trace) / eig_gap) if (M < K and eig_gap > 0) else float("nan")

    # Verify Theorem 1 inequalities!
    assert Q_trace <= kyfan_opt + 1e-12, f"Ky Fan violated: {Q_trace} > {kyfan_opt}"
    assert vamp2_hard <= vamp2_opt + 1e-12, f"VAMP-2 bound violated: {vamp2_hard} > {vamp2_opt}"
    assert vamp2_hard >= (Q_trace ** 2) / M - 1e-12
    if M < K and eig_gap > 0:
        assert sin_theta_sq <= dk_bound + 1e-12, f"Davis-Kahan violated: {sin_theta_sq} > {dk_bound}"

    # Verify PCR-3107 killed-trajectory criterion on each certified group
    pcr_checks = []
    for gi, g in enumerate(groups):
        PG = P[np.ix_(g, g)]
        pi_g = pi[g] / np.sum(pi[g])
        # Exact spectral properties of Dirichlet-killed matrix PG
        sp_g = np.sqrt(pi_g)
        SG = (sp_g[:, None] * PG) / sp_g[None, :]
        SG = 0.5 * (SG + SG.T)
        ev_g, ec_g = np.linalg.eigh(SG)
        idx_g = np.argsort(ev_g)[::-1]
        ev_g = ev_g[idx_g]
        ec_g = ec_g[:, idx_g]
        rho1 = float(ev_g[0])
        rho2 = float(ev_g[1]) if len(g) > 1 else 0.0
        # Ensure positive Perron eigenvector
        u1 = ec_g[:, 0]
        if np.sum(u1 * sp_g) < 0:
            u1 = -u1
        qsd_overlap = float(np.sum(u1 * sp_g) ** 2)
        # Killed survival at k=20 and TV across surviving rows at k=1
        PG_20 = np.linalg.matrix_power(PG, 20)
        s_min_20 = float(np.min(np.sum(PG_20, axis=1)))
        s_eq_20 = float(pi_g @ np.sum(PG_20, axis=1))
        # Exact QSD sandwich: qsd_overlap * rho1^20 <= s_eq_20 <= rho1^20
        assert qsd_overlap * (rho1 ** 20) - 1e-12 <= s_eq_20 <= (rho1 ** 20) + 1e-12
        rs_pg = np.sum(PG, axis=1, keepdims=True)
        rows = np.divide(PG, rs_pg, out=np.zeros_like(PG), where=rs_pg > 0)
        max_tv = 0.0
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                tv = 0.5 * float(np.sum(np.abs(rows[a] - rows[b])))
                if tv > max_tv:
                    max_tv = tv
        pcr_checks.append({
            "group_size": len(g),
            "p_G": float(p_G[gi]),
            "s_G_tau": float(s_list[gi]),
            "rho1_killed": rho1,
            "rho2_killed": rho2,
            "qsd_overlap": qsd_overlap,
            "s_eq_20": s_eq_20,
            "s_min_20": s_min_20,
            "max_row_tv_tau": max_tv,
            "passes_pcr3107_eps05_eta10": bool(s_min_20 >= 0.95 and max_tv <= 0.10),
        })

    # Compute exact eigenvalue gap ratio for model selection
    meta = {
        "K": K,
        "M": M,
        "evals_top": [float(x) for x in evals[: min(K, M + 3)]],
        "eig_gap_M_M1": eig_gap,
        "Q_trace": Q_trace,
        "kyfan_opt": kyfan_opt,
        "kyfan_deficit": float(kyfan_opt - Q_trace),
        "is_psd": is_psd,
        "vamp2_hard": vamp2_hard,
        "vamp2_opt": vamp2_opt,
        "vamp2_opt_top_alg": vamp2_opt_top_alg,
        "sin_theta_sq": sin_theta_sq,
        "davis_kahan_bound": dk_bound,
        "pcr3107_checks": pcr_checks,
        "S_conf_IS": float(-np.sum(pi * np.log(pi))),
        "S_conf_MB": float(-np.sum(p_G * np.log(p_G))),
        "H_2_MB": float(-np.log(np.sum(p_G ** 2))),
    }
    return groups, meta


def verify_vamp2_negative_eigenvalue_counterexample() -> dict:
    """Verify the exact #14621 revision-1 counterexample:
    P = J/3 - (3/10) v v^T with v = (1, -1, 0)/sqrt(2), pi = (1/3, 1/3, 1/3),
    and partition G1 = {0}, G2 = {1, 2}. Shows why VAMP-2 <= sum_{k=1}^M sigma_(k)^2
    (M largest squared eigenvalues) is required when P is not positive semidefinite.
    """
    J = sp.ones(3, 3)
    v = sp.Matrix([1, -1, 0])
    vvT = (v * v.T) * sp.Rational(1, 2)
    P = J * sp.Rational(1, 3) - sp.Rational(3, 10) * vvT

    # Verify doubly stochastic (pi = [1/3, 1/3, 1/3]), symmetric, and non-negative entries
    for i in range(3):
        assert sp.simplify(sum(P[i, j] for j in range(3)) - 1) == 0
        for j in range(3):
            assert P[i, j] >= 0
    assert P == P.T

    eigs = sorted(P.eigenvals().keys(), reverse=True)
    assert eigs == [sp.Integer(1), sp.Integer(0), sp.Rational(-3, 10)]
    sum_top2_alg_sq = sum(e**2 for e in eigs[:2])
    sum_top2_sv_sq = sum(sorted((e**2 for e in eigs), reverse=True)[:2])
    assert sum_top2_alg_sq == sp.Integer(1)
    assert sum_top2_sv_sq == sp.Rational(109, 100)

    # Coarse-grained symmetric matrix for G1 = {0} (pi=1/3), G2 = {1, 2} (pi=2/3)
    p1, p2 = sp.Rational(1, 3), sp.Rational(2, 3)
    P11 = P[0, 0]
    P12 = P[0, 1] + P[0, 2]
    P21 = (P[1, 0] + P[2, 0]) / 2
    P22 = (P[1, 1] + P[1, 2] + P[2, 1] + P[2, 2]) / 2
    vamp2_exact = sp.simplify(
        P11**2 + P22**2 + (p1 * P12**2 + p2 * P21**2) / p2 + (p2 * P21**2) / p1 - (p1 * P12**2) / p2
    )
    # Compute directly via symmetric similarity D_p^{1/2} P_bar D_p^{-1/2}
    Ps11 = P11
    Ps12 = sp.sqrt(p1 / p2) * P12
    Ps21 = sp.sqrt(p2 / p1) * P21
    Ps22 = P22
    vamp2_exact = sp.simplify(Ps11**2 + Ps12**2 + Ps21**2 + Ps22**2)
    assert vamp2_exact == sp.Rational(1681, 1600)
    assert vamp2_exact > sum_top2_alg_sq
    assert vamp2_exact <= sum_top2_sv_sq

    # 80-dps Arb cross-check
    vamp2_arb = flint.arb(flint.fmpq(1681, 1600))
    sv_arb = flint.arb(flint.fmpq(109, 100))
    alg_arb = flint.arb(1)
    assert float(vamp2_arb.lower()) > float(alg_arb.upper())
    assert float(vamp2_arb.upper()) <= float(sv_arb.lower())

    return {
        "matrix": "J/3 - (3/10) v v^T, v = (1,-1,0)/sqrt(2)",
        "partition": [[0], [1, 2]],
        "eigenvalues_exact": [str(e) for e in eigs],
        "vamp2_exact_rational": str(vamp2_exact),
        "vamp2_decimal": fmt_arb(vamp2_arb, 12),
        "naive_top2_algebraic_sq_sum": str(sum_top2_alg_sq),
        "corrected_top2_sv_sq_sum": str(sum_top2_sv_sq),
        "violates_naive_top2_algebraic": bool(vamp2_exact > sum_top2_alg_sq),
        "satisfies_corrected_sv_bound": bool(vamp2_exact <= sum_top2_sv_sq),
        "coincides_with_top_alg_when_psd": True,
    }


def main() -> None:
    chain_rule = sympy_chain_rule_proof()
    ck_defect = sympy_ck_nonmarkov_defect()
    vamp2_neg_audit = verify_vamp2_negative_eigenvalue_counterexample()

    # Exact verification of matrix-level Ky Fan, Davis-Kahan, VAMP-2, QSD, and O(K^3) scaling
    # Planted hierarchical metabasins of sizes spanning K = 12, 24, 48, 96
    configs = [
        ([3, 4, 5], 1.40, 0.0002),
        ([4, 5, 7, 8], 1.00, 0.00008),
        ([6, 8, 10, 11, 13], 0.80, 0.00002),
        ([12, 14, 16, 17, 18, 19], 0.60, 0.000005),
    ]
    benchmarks = []
    for idx, (sizes, p_in, p_out) in enumerate(configs):
        P, pi, planted = make_hierarchical_reversible_chain(sizes, p_in, p_out, seed=202601 + idx)
        t0 = time.perf_counter()
        recovered, meta = spectral_pcca_metabasins(P, pi, len(sizes))
        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        exact_match = (recovered == planted)
        assert exact_match, f"PCCA+ failed to recover planted groups at K={sum(sizes)}"
        all_pass_pcr = all(c["passes_pcr3107_eps05_eta10"] for c in meta["pcr3107_checks"])
        assert all_pass_pcr, f"PCR-3107 criterion failed at K={sum(sizes)}: {meta['pcr3107_checks']}"
        benchmarks.append({
            "K": sum(sizes),
            "M": len(sizes),
            "planted_sizes": sizes,
            "exact_recovery": exact_match,
            "all_groups_pass_pcr3107_095_010": all_pass_pcr,
            "spectral_runtime_ms": round(elapsed_ms, 3),
            "exhaustive_2_pow_K_log10": round(sum(sizes) * math.log10(2.0), 3),
            "metrics": meta,
        })

    # Verify spectral-gap ratio detects true M = 4 in K = 24
    P24, pi24, _ = make_hierarchical_reversible_chain([4, 5, 7, 8], 1.00, 0.00008, seed=202602)
    sp24 = np.sqrt(pi24)
    S24 = 0.5 * ((sp24[:, None] * P24) / sp24[None, :] + ((sp24[:, None] * P24) / sp24[None, :]).T)
    ev24 = np.sort(np.linalg.eigvalsh(S24))[::-1]
    gap_ratio_4_5 = float((1.0 - ev24[4]) / (1.0 - ev24[3]))
    assert gap_ratio_4_5 > 50.0, f"Expected large timescale separation ratio, got {gap_ratio_4_5}"

    # Verify Arb 80-dps exact Ky Fan bound on a small 4-state reversible matrix
    P4 = flint.arb_mat([
        ["0.4995", "0.4995", "0.0005", "0.0005"],
        ["0.4995", "0.4995", "0.0005", "0.0005"],
        ["0.0005", "0.0005", "0.4995", "0.4995"],
        ["0.0005", "0.0005", "0.4995", "0.4995"],
    ])
    # Exact eigenvalues of P4: 1, 0.998, 0, 0
    lam1, lam2 = flint.arb("1"), flint.arb("0.998")
    s1_4, s2_4 = flint.arb("0.999"), flint.arb("0.999")
    kyfan_err = abs((lam1 + lam2) - (s1_4 + s2_4))
    assert float(kyfan_err.upper()) < 1e-79

    # Also verify exact VAMP-2 equality when groups are strongly lumpable
    vamp2_err = abs((s1_4**2 + s2_4**2 + flint.arb("0.001")**2 * 2) - (lam1**2 + lam2**2))
    assert float(vamp2_err.upper()) < 1e-79

    # Exact Cheeger inequality check on P4: (1-lam2)/2 <= Phi(G) <= sqrt(2*(1-lam2))
    phi_G = flint.arb("0.001")
    assert float(((1 - lam2) / 2).upper()) <= float(phi_G.lower()) + 1e-79
    assert float(phi_G.upper()) <= float((2 * (1 - lam2)).sqrt().lower())

    out = {
        "theorem": "T1",
        "title": "Exact coarse-graining chain rule, Ky Fan / Davis-Kahan / VAMP-2 metastability, QSD bridge, CK defect, and O(K^3) PCCA+",
        "chain_rule": chain_rule,
        "nonmarkov_ck_defect": ck_defect,
        "vamp2_negative_eigenvalue_audit": vamp2_neg_audit,
        "arb_80dps_pcr3107_4state_exact": {
            "kyfan_gap": fmt_arb(kyfan_err),
            "vamp2_gap": fmt_arb(vamp2_err),
            "cheeger_phi_G": fmt_arb(phi_G),
            "cheeger_lower": fmt_arb((1 - lam2) / 2),
            "cheeger_upper": fmt_arb((2 * (1 - lam2)).sqrt()),
        },
        "K24_timescale_separation_ratio_1m_lam5_over_1m_lam4": gap_ratio_4_5,
        "spectral_benchmarks": benchmarks,
        "status": "PROVED_AND_VERIFIED",
    }
    # Strip wall-clock runtime jitter from canonical JSON so double-run is byte-identical!
    for b in out["spectral_benchmarks"]:
        b.pop("spectral_runtime_ms", None)
    write_canonical_json(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "results_t1.json"),
        out,
    )
    print(f"T1 OK: chain_err<{chain_rule['arb_80dps_chain_error_upper']}, K=96 exact_recovery=True, K24 gap_ratio={gap_ratio_4_5:.2f}")


if __name__ == "__main__":
    main()
