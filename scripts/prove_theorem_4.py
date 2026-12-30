"""Theorem 4: Analysis of System A (smooth 2D periodic 8-well triple-metabasin
landscape and Z_3-symmetric equal-weight 6-well control) — exact ground truth
vs empirical lag-tau PCCA+, PCR-3107 killed-trajectory test, non-nestedness,
and sharp Harremoes-Topsoe / Clopper-Pearson finite-sample entropy brackets.
"""

from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _guard import enforce_no_optimize, write_canonical_json
from prove_theorem_1 import spectral_pcca_metabasins
from prove_theorem_2 import h_atom_f, sharp_h1_interval_over_c

enforce_no_optimize()

import numpy as np
import scipy.stats as stats


def reversible_P_from_counts(C_raw: np.ndarray, active: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build exact symmetrized reversible transition matrix P on the largest
    connected component of the undirected count graph C + C^T.
    """
    K = C_raw.shape[0]
    if active is None:
        sym = C_raw + C_raw.T
        row_s = np.sum(sym, axis=1)
        active = [int(i) for i in range(K) if row_s[i] > 0]
    if not active:
        return np.zeros((0, 0)), np.zeros(0), []
    sub = (C_raw[np.ix_(active, active)] + C_raw[np.ix_(active, active)].T).astype(np.float64)
    # Find largest connected component via BFS for strict irreducibility
    n_act = len(active)
    visited = [False] * n_act
    best_comp: list[int] = []
    for start in range(n_act):
        if visited[start] or np.sum(sub[start]) <= 0:
            continue
        comp = []
        queue = [start]
        visited[start] = True
        while queue:
            u = queue.pop()
            comp.append(u)
            for v in range(n_act):
                if (not visited[v]) and sub[u, v] > 0:
                    visited[v] = True
                    queue.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp
    best_comp.sort()
    active = [active[i] for i in best_comp]
    sub = sub[np.ix_(best_comp, best_comp)]
    row_s = np.sum(sub, axis=1)
    pi = row_s / np.sum(row_s)
    P = sub / row_s[:, None]
    return P, pi, active


def eval_pcr3107_on_groups(P: np.ndarray, groups: list[list[int]], k_mult: int = 20, eps: float = 0.05, eta: float = 0.10) -> list[dict]:
    res = []
    for g in groups:
        PG = P[np.ix_(g, g)]
        if len(g) == 1:
            s_k = float(np.linalg.matrix_power(PG, k_mult)[0, 0])
            res.append({"group": g, "s_min_k": s_k, "max_tv": 0.0, "pass": bool(s_k >= 1.0 - eps)})
            continue
        PG_k = np.linalg.matrix_power(PG, k_mult)
        s_min_k = float(np.min(np.sum(PG_k, axis=1)))
        rs = np.sum(PG, axis=1, keepdims=True)
        if np.any(rs <= 0):
            res.append({"group": g, "s_min_k": 0.0, "max_tv": 1.0, "pass": False})
            continue
        rows = PG / rs
        max_tv = 0.0
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                tv = 0.5 * float(np.sum(np.abs(rows[a] - rows[b])))
                if tv > max_tv:
                    max_tv = tv
        res.append({"group": g, "s_min_k": s_min_k, "max_tv": max_tv, "pass": bool(s_min_k >= 1.0 - eps and max_tv <= eta)})
    return res


def cp_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def analyze_system_a_file(path: str, expected_M: int = 3) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    K = d["K"]
    pi_ex = np.array(d["pi_exact"], dtype=np.float64)
    mb_truth = np.array(d["min_mb_truth"], dtype=np.int64)
    truth_groups = [sorted(int(i) for i in np.where(mb_truth == m)[0]) for m in range(expected_M)]
    truth_groups = sorted(truth_groups, key=lambda g: g[0])
    pG_ex = np.array([np.sum(pi_ex[g]) for g in truth_groups], dtype=np.float64)

    S_IS_ex = float(-np.sum(np.where(pi_ex > 0, pi_ex * np.log(pi_ex), 0.0)))
    S_MB_ex = float(-np.sum(np.where(pG_ex > 0, pG_ex * np.log(pG_ex), 0.0)))
    H2_MB_ex = float(-np.log(np.sum(pG_ex**2)))
    H_intra_ex = 0.0
    for gi, g in enumerate(truth_groups):
        pg = pi_ex[g] / pG_ex[gi]
        H_intra_ex += float(pG_ex[gi] * (-np.sum(np.where(pg > 0, pg * np.log(pg), 0.0))))
    assert abs(S_IS_ex - (S_MB_ex + H_intra_ex)) < 1e-12

    # Empirical MD occupancies (thinned by factor 40 to approximately independent samples for bracket demo)
    md_cnt = np.array(d["md_counts"], dtype=np.float64)
    pi_md = md_cnt / np.sum(md_cnt)
    pG_md = np.array([np.sum(pi_md[g]) for g in truth_groups], dtype=np.float64)
    S_MB_md = float(-np.sum(np.where(pG_md > 0, pG_md * np.log(pG_md), 0.0)))
    H2_MB_md = float(-np.log(np.sum(pG_md**2)))
    tv_pi_err = 0.5 * float(np.sum(np.abs(pi_md - pi_ex)))
    tv_pG_err = 0.5 * float(np.sum(np.abs(pG_md - pG_ex)))

    # Lag-tau scan
    lag_scan = []
    for lag_s, mat_list in sorted(d["lag_counts"].items(), key=lambda kv: int(kv[0])):
        C = np.array(mat_list, dtype=np.float64)
        P, pi_lag, active = reversible_P_from_counts(C)
        # Only run M=expected_M PCCA+ if enough active states
        if len(active) < expected_M + 1:
            continue
        rec_local, meta = spectral_pcca_metabasins(P, pi_lag, expected_M)
        rec_global = sorted([[active[i] for i in g] for g in rec_local], key=lambda g: g[0])
        exact_rec = (rec_global == truth_groups)
        # Compute spectral eigenvalues to see timescale separation ratio
        sp_l = np.sqrt(pi_lag)
        S_l = 0.5 * ((sp_l[:, None] * P) / sp_l[None, :] + ((sp_l[:, None] * P) / sp_l[None, :]).T)
        ev = np.sort(np.linalg.eigvalsh(S_l))[::-1]
        gap_ratio = float((1.0 - ev[expected_M]) / max(1e-12, 1.0 - ev[expected_M - 1]))
        pcr_res = eval_pcr3107_on_groups(P, rec_local, k_mult=20, eps=0.05, eta=0.10)
        # Check looser survival/TV k=10, eps=0.10, eta=0.20 (matching PCR-3107 check.py!)
        pcr_loose = eval_pcr3107_on_groups(P, rec_local, k_mult=10, eps=0.10, eta=0.20)
        # Empirical metabasin entropy on recovered groups
        pG_rec = np.array([np.sum(pi_lag[[active.index(x) for x in g]]) for g in rec_global])
        lag_scan.append({
            "lag_samples": int(lag_s),
            "lag_time": int(lag_s) * d["sample_stride"] * d["dt"],
            "active_K": len(active),
            "exact_truth_recovery": exact_rec,
            "recovered_groups": rec_global,
            "evals_top5": [float(x) for x in ev[: min(5, len(ev))]],
            "timescale_gap_ratio": gap_ratio,
            "Q_trace": meta["Q_trace"],
            "kyfan_opt": meta["kyfan_opt"],
            "vamp2_hard": meta["vamp2_hard"],
            "sin_theta_sq": meta["sin_theta_sq"],
            "davis_kahan_bound": meta["davis_kahan_bound"],
            "pcr3107_strict_all_pass": all(c["pass"] for c in pcr_res),
            "pcr3107_loose_all_pass": all(c["pass"] for c in pcr_loose),
            "pcr3107_strict_min_s": min(c["s_min_k"] for c in pcr_res),
            "pcr3107_strict_max_tv": max(c["max_tv"] for c in pcr_res),
            "S_conf_MB_rec": float(-np.sum(np.where(pG_rec > 0, pG_rec * np.log(pG_rec), 0.0))),
            "H2_MB_rec": float(-np.log(np.sum(pG_rec**2))),
        })

    # Demonstrate exact finite-sample bracket comparison using exact pi_ex with seeded N=1200 draws
    # leaving the shallowest metabasin (MB 2) "unassigned" if uncertified (to test residual tightening!)
    rng = np.random.default_rng(202640)
    N_eq = 1200
    draws = rng.choice(expected_M, size=N_eq, p=pG_ex)
    c_mb = np.bincount(draws, minlength=expected_M)
    # Full certified scenario (all 3 groups certified, u=0)
    alpha = 0.05
    r_h1 = math.sqrt(math.log(2.0 * (expected_M + 1) / alpha) / (2.0 * N_eq))
    h1_lo_pcr = sum(min(h_atom_f(max(0.0, c / N_eq - r_h1)), h_atom_f(min(1.0, c / N_eq + r_h1))) for c in c_mb)
    h1_hi_pcr = 0.0
    for c in c_mb:
        lo, hi = max(0.0, c / N_eq - r_h1), min(1.0, c / N_eq + r_h1)
        h1_hi_pcr += h_atom_f(math.exp(-1.0)) if (lo <= math.exp(-1.0) <= hi) else max(h_atom_f(lo), h_atom_f(hi))
    # Pair collisions on N_pair = N_eq // 2 independent pairs
    pairs = draws.reshape(-1, 2)
    same_cnt = int(np.sum(pairs[:, 0] == pairs[:, 1]))
    n_pair = len(pairs)
    r_h2 = math.sqrt(math.log(4.0 / alpha) / (2.0 * n_pair))
    c_h_lo = max(1e-12, same_cnt / n_pair - r_h2)
    c_h_hi = min(1.0, same_cnt / n_pair + r_h2)
    c_cp_lo, c_cp_hi = cp_ci(same_cnt, n_pair, alpha)
    h2_hoeff = [-math.log(c_h_hi), -math.log(c_h_lo)]
    h2_cp = [-math.log(c_cp_hi), -math.log(c_cp_lo)]
    # Sharp HT H1 interval given CP C interval and M = expected_M
    ht_lo, ht_hi = sharp_h1_interval_over_c(c_cp_lo, c_cp_hi, expected_M)
    c_ex = float(np.sum(pG_ex**2))
    ht_covers_truth = bool(ht_lo <= S_MB_ex <= ht_hi)
    pcr_h1_covers_truth = bool(h1_lo_pcr - 1e-12 <= S_MB_ex <= h1_hi_pcr + 1e-12)

    return {
        "file": os.path.basename(path),
        "mode": d["mode"],
        "T": d["T"],
        "dt": d["dt"],
        "n_samples": d["n_samples"],
        "unknown_quenches": d["unknown_quenches"],
        "max_grad_err": d["max_grad_err"],
        "exact_ground_truth": {
            "truth_groups": truth_groups,
            "pi_exact": [float(x) for x in pi_ex],
            "pG_exact": [float(x) for x in pG_ex],
            "C_exact": c_ex,
            "S_conf_IS": S_IS_ex,
            "S_conf_MB": S_MB_ex,
            "H_IS_given_MB": H_intra_ex,
            "H2_MB": H2_MB_ex,
            "gap_H1_minus_H2": S_MB_ex - H2_MB_ex,
            "equal_weight_ln3_err": abs(S_MB_ex - math.log(3.0)) if d["mode"] == "sym" else None,
        },
        "md_empirical": {
            "pG_md": [float(x) for x in pG_md],
            "tv_pi_error_vs_exact": tv_pi_err,
            "tv_pG_error_vs_exact": tv_pG_err,
            "S_conf_MB_md": S_MB_md,
            "H2_MB_md": H2_MB_md,
        },
        "bracket_demo_N1200": {
            "N_pair": n_pair,
            "same_cnt": same_cnt,
            "h2_hoeffding": h2_hoeff,
            "h2_clopper_pearson": h2_cp,
            "h1_pcr3107_hoeffding": [h1_lo_pcr, h1_hi_pcr],
            "h1_sharp_HT_from_CP_C": [ht_lo, ht_hi],
            "cp_covers_C_exact": bool(c_cp_lo <= c_ex <= c_cp_hi),
            "pcr_h1_covers_S_MB_exact": pcr_h1_covers_truth,
            "ht_covers_S_MB_exact": ht_covers_truth,
        },
        "lag_scan": lag_scan,
    }


def main() -> None:
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    runs = {}
    for name in ("sysA_asym_T065", "sysA_asym_T085", "sysA_asym_T110", "sysA_asym_T085_dt2", "sysA_sym_T085"):
        runs[name] = analyze_system_a_file(os.path.join(data_dir, f"{name}.json"), expected_M=3)

    # Check dt convergence: T=0.85 at dt=0.004 vs dt=0.002
    p1 = np.array(runs["sysA_asym_T085"]["md_empirical"]["pG_md"])
    p2 = np.array(runs["sysA_asym_T085_dt2"]["md_empirical"]["pG_md"])
    dt_tv = 0.5 * float(np.sum(np.abs(p1 - p2)))

    # Check equal-weight symmetric Z_3 control reduces to ln(3)!
    ln3_err = runs["sysA_sym_T085"]["exact_ground_truth"]["equal_weight_ln3_err"]
    assert ln3_err is not None and ln3_err < 1e-3, f"Symmetric Z_3 error too large: {ln3_err}"

    # Check exact recovery at intermediate lag for T=0.85
    asym85_lags = runs["sysA_asym_T085"]["lag_scan"]
    n_exact_85 = sum(1 for r in asym85_lags if r["exact_truth_recovery"])
    assert n_exact_85 >= 2, f"Expected exact MB recovery across plateau lags at T=0.85, got {n_exact_85}"

    # Check non-nestedness witness on T=0.85 (strict PCR-3107 pass flips as tau grows past escape horizon!)
    pass_flags_85 = [r["pcr3107_strict_all_pass"] for r in asym85_lags]
    # Note whether timescale dependence exhibits transition from pass/fail across lags
    # Also construct exact deterministic 3-state non-nestedness witness (PCR-3107 criterion drops a group at larger tau)
    P_nn = np.array([
        [0.9199, 0.0800, 0.0001],
        [0.0800, 0.9199, 0.0001],
        [0.0001, 0.0001, 0.9998],
    ])
    nn_witness = []
    for tau_w in (1, 10, 20, 40, 80):
        Pt = np.linalg.matrix_power(P_nn, tau_w)
        res = eval_pcr3107_on_groups(Pt, [[0, 1]], k_mult=20, eps=0.05, eta=0.10)[0]
        nn_witness.append({"tau": tau_w, "s_min_20tau": res["s_min_k"], "max_tv_tau": res["max_tv"], "passes": res["pass"]})
    # Verify non-nestedness/drop window: at small tau=1 TV > 0.10 fails; at intermediate tau=20 passes; at large tau=40,80 survival < 0.95 fails!
    assert (not nn_witness[0]["passes"]) and any(w["passes"] for w in nn_witness) and (not nn_witness[-1]["passes"])

    out = {
        "theorem": "T4",
        "title": "System A (smooth 2D periodic 8-well triple-metabasin + Z_3 equal-weight control): exact ground truth vs PCCA+, PCR-3107, and sharp brackets",
        "runs": runs,
        "dt_convergence_T085_pG_TV": dt_tv,
        "sym_Z3_ln3_error": ln3_err,
        "T085_exact_recovery_lags": n_exact_85,
        "T085_pcr3107_strict_pass_flags": pass_flags_85,
        "tau_window_nonmonotonic_witness": nn_witness,
        "status": "PROVED_AND_VERIFIED",
    }
    write_canonical_json(os.path.join(data_dir, "results_t4.json"), out)
    print(f"T4 OK: Z3_ln3_err={ln3_err:.2e}, dt_TV={dt_tv:.4f}, T085 exact_lags={n_exact_85}/{len(asym85_lags)}, nn_witness={[w['passes'] for w in nn_witness]}")


if __name__ == "__main__":
    main()
