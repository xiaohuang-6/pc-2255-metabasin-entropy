"""Theorem 5: Operational metabasin grouping and configurational-entropy
estimation on a genuine smooth classical glass-forming liquid (System B:
2D periodic binary Kob-Andersen Lennard-Jones liquid, C^2 shifted cutoff).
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
from prove_theorem_4 import cp_ci, eval_pcr3107_on_groups, reversible_P_from_counts

enforce_no_optimize()

import numpy as np


def u_stat_collision(counts: np.ndarray) -> float:
    n = float(np.sum(counts))
    if n < 2:
        return 0.0
    return float(np.sum(counts * (counts - 1.0)) / (n * (n - 1.0)))


def entropy_estimators_from_counts(counts: np.ndarray) -> dict:
    n = float(np.sum(counts))
    nz = counts[counts > 0].astype(np.float64)
    p = nz / n
    k_obs = len(nz)
    h1_plug = float(-np.sum(p * np.log(p)))
    h1_mm = h1_plug + (k_obs - 1.0) / (2.0 * n)
    f1 = int(np.sum(nz == 1))
    f1_adj = f1 if f1 < n else (n - 1.0)
    cov_gt = max(1e-6, 1.0 - f1_adj / n)
    p_adj = p * cov_gt
    h1_cs = float(-np.sum(p_adj * np.log(p_adj) / np.maximum(1e-12, 1.0 - (1.0 - p_adj) ** n)))
    c_u = u_stat_collision(nz)
    h2_u = -math.log(c_u) if c_u > 0 else float("inf")
    h2_plug = -math.log(float(np.sum(p * p)))
    return {
        "N": int(n),
        "K_obs": k_obs,
        "singletons_f1": f1,
        "good_turing_coverage": cov_gt,
        "H1_plugin": h1_plug,
        "H1_miller_madow": h1_mm,
        "H1_chao_shen": h1_cs,
        "C_ustat": c_u,
        "H2_plugin": h2_plug,
        "H2_ustat": h2_u,
        "gap_H1_minus_H2_plugin": h1_plug - h2_plug,
        "gap_H1_minus_H2_ustat": (h1_plug - h2_u) if math.isfinite(h2_u) else None,
        "gap_H1_minus_H2_ustat_pct_of_H1_IS": (100.0 * (h1_plug - h2_u) / h1_plug) if (math.isfinite(h2_u) and h1_plug > 0) else None,
        "scope_label": "inherent_structure_level_not_metabasin",
    }


def compute_grouping_metrics(
    P: np.ndarray,
    pi_act: np.ndarray,
    active: list[int],
    d: dict,
    all_counts: np.ndarray,
    top_counts: np.ndarray,
    lag_s: int,
    M_use: int,
) -> dict:
    """Compute PCCA+, PCR-3107, chain-rule, and full-liquid bracket metrics at explicit M_use."""
    groups_loc, meta = spectral_pcca_metabasins(P, pi_act, M_use)
    pcr_strict = eval_pcr3107_on_groups(P, groups_loc, k_mult=20, eps=0.05, eta=0.10)
    pcr_loose = eval_pcr3107_on_groups(P, groups_loc, k_mult=10, eps=0.10, eta=0.20)

    # Exact chain-rule decomposition on active component: S_conf^IS = S_conf^MB + H(IS|MB)
    pG = np.array([np.sum(pi_act[g]) for g in groups_loc], dtype=np.float64)
    S_IS_act = float(-np.sum(np.where(pi_act > 0, pi_act * np.log(pi_act), 0.0)))
    S_MB_act = float(-np.sum(np.where(pG > 0, pG * np.log(pG), 0.0)))
    H2_MB_act = float(-np.log(np.sum(pG**2)))
    H_intra_act = 0.0
    for gi, g in enumerate(groups_loc):
        pg = pi_act[g] / pG[gi]
        H_intra_act += float(pG[gi] * (-np.sum(np.where(pg > 0, pg * np.log(pg), 0.0))))
    assert abs(S_IS_act - (S_MB_act + H_intra_act)) < 1e-12

    # Full-liquid (including unassigned tail outside active top-K) conservative residual-mass bracket
    u_obs = 1.0 - float(np.sum(top_counts[active]) / np.sum(all_counts))
    pG_full_obs = pG * (1.0 - u_obs)
    n_eff = max(20, int(d["n_samples"] // max(4, 2 * int(lag_s))))
    alpha = 0.05
    C_obs = float(np.sum(pG_full_obs**2))
    r_pcr = math.sqrt(math.log(4.0 / alpha) / (2.0 * n_eff))
    C_lo_h = max(1e-12, C_obs - r_pcr)
    C_hi_h = min(1.0, C_obs + r_pcr)
    u_hi_h = min(1.0, u_obs + r_pcr)
    h2_hoeff = [-math.log(min(1.0, C_hi_h + u_hi_h**2)), -math.log(C_lo_h)]
    k_c = int(round(C_obs * n_eff))
    k_u = int(round(u_obs * n_eff))
    c_cp_lo, c_cp_hi = cp_ci(k_c, n_eff, alpha / 2.0)
    _, u_cp_hi = cp_ci(k_u, n_eff, alpha / 2.0)
    h2_cp = [-math.log(min(1.0, c_cp_hi + u_cp_hi**2)), -math.log(max(1e-12, c_cp_lo))]
    M_res_obs = max(1, int(d["K_distinct"] - len(active)))
    h1_uncond_lo = float(-np.sum(np.where(pG_full_obs > 0, pG_full_obs * np.log(pG_full_obs), 0.0))) + h_atom_f(u_obs)
    h1_pcr_cond_hi = float(-np.sum(np.where(pG_full_obs > 0, pG_full_obs * np.log(pG_full_obs), 0.0))) + (
        0.0 if u_obs <= 0 else u_obs * math.log(M_res_obs / u_obs)
    )
    tail_cnt = all_counts[d["K_top"] :]
    unass_idx = [i for i in range(len(top_counts)) if i not in set(active)]
    unass_cnts = np.concatenate([top_counts[unass_idx], tail_cnt]) if len(unass_idx) or len(tail_cnt) else np.array([])
    if len(unass_cnts) > 0 and u_obs > 0:
        q_tilde = unass_cnts / float(np.sum(unass_cnts))
        c_tilde_obs = max(1.0 / M_res_obs, float(np.sum(q_tilde**2)))
        _, ht_hi_res = sharp_h1_interval_over_c(c_tilde_obs, c_tilde_obs, M_res_obs)
        h1_ht_cond_hi = float(-np.sum(np.where(pG_full_obs > 0, pG_full_obs * np.log(pG_full_obs), 0.0))) + u_obs * (
            math.log(1.0 / u_obs) + ht_hi_res
        )
    else:
        h1_ht_cond_hi = h1_pcr_cond_hi

    return {
        "M_used": M_use,
        "group_sizes": [len(g) for g in groups_loc],
        "group_weights_active": [float(x) for x in pG],
        "Q_trace": meta["Q_trace"],
        "kyfan_opt": meta["kyfan_opt"],
        "is_psd": meta["is_psd"],
        "vamp2_hard": meta["vamp2_hard"],
        "vamp2_opt": meta["vamp2_opt"],
        "sin_theta_sq": meta["sin_theta_sq"],
        "davis_kahan_bound": meta["davis_kahan_bound"],
        "pcr3107_strict_pass_count": sum(1 for c in pcr_strict if c["pass"]),
        "pcr3107_loose_pass_count": sum(1 for c in pcr_loose if c["pass"]),
        "pcr3107_strict_min_s": min(c["s_min_k"] for c in pcr_strict),
        "pcr3107_strict_max_tv": max(c["max_tv"] for c in pcr_strict),
        "S_IS_active": S_IS_act,
        "S_MB_active": S_MB_act,
        "H_IS_given_MB_active": H_intra_act,
        "H2_MB_active": H2_MB_act,
        "gap_H1_minus_H2_MB_active": S_MB_act - H2_MB_act,
        "gap_pct_of_S_MB_active": (100.0 * (S_MB_act - H2_MB_act) / S_MB_act) if S_MB_act > 0 else 0.0,
        "n_eff_bracket_demo": n_eff,
        "H2_hoeffding_bracket_full": h2_hoeff,
        "H2_cp_bracket_full": h2_cp,
        "H1_uncond_lo_plugin_full": h1_uncond_lo,
        "H1_pcr_cond_hi_Mres_obs": h1_pcr_cond_hi,
        "H1_ht_cond_hi_Mres_obs": h1_ht_cond_hi,
    }


def analyze_bmlj_file(path: str, M_target: int = 4) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    assert d["rc_v_err"] < 1e-6 and d["rc_f_err"] < 1e-5, f"C^2 continuity error: {d['rc_v_err']}, {d['rc_f_err']}"
    assert d["max_grad_err"] < 1e-5, f"Gradient FD error: {d['max_grad_err']}"
    assert d["quench_fails"] == 0, f"Unexpected quench failures: {d['quench_fails']}"

    all_counts = np.array(d["all_counts_desc"], dtype=np.float64)
    is_stats = entropy_estimators_from_counts(all_counts)
    top_counts = np.array(d["top_counts"], dtype=np.float64)
    top_mass = float(np.sum(top_counts) / np.sum(all_counts))

    # Lag-tau spectral scan on the top-K_top active connected component
    lag_results = []
    for lag_s, info in sorted(d["lag_counts"].items(), key=lambda kv: int(kv[0])):
        C = np.array(info["matrix"], dtype=np.float64)
        P, pi_act, active = reversible_P_from_counts(C)
        if len(active) < 6:
            continue
        sp_a = np.sqrt(pi_act)
        S_a = 0.5 * ((sp_a[:, None] * P) / sp_a[None, :] + ((sp_a[:, None] * P) / sp_a[None, :]).T)
        ev = np.sort(np.linalg.eigvalsh(S_a))[::-1]
        # Best spectral-gap ratio across M=2..6
        best_gap_M = 2
        best_gap_val = 0.0
        for mm in range(2, min(7, len(ev) - 1)):
            gval = float((1.0 - ev[mm]) / max(1e-12, 1.0 - ev[mm - 1]))
            if gval > best_gap_val:
                best_gap_val = gval
                best_gap_M = mm

        M_use = min(M_target, len(active) - 2)
        m4 = compute_grouping_metrics(P, pi_act, active, d, all_counts, top_counts, int(lag_s), M_use)
        mb = compute_grouping_metrics(P, pi_act, active, d, all_counts, top_counts, int(lag_s), min(best_gap_M, len(active) - 2))
        u_obs = 1.0 - float(np.sum(top_counts[active]) / np.sum(all_counts))

        entry = {
            "lag_samples": int(lag_s),
            "lag_time": int(lag_s) * d["sample_stride"] * d["dt"],
            "active_K": len(active),
            "in_top_pair_fraction": float(info["in_top_pairs"] / max(1, info["total_pairs"])),
            "unassigned_mass_u": u_obs,
            "evals_top6": [float(x) for x in ev[: min(6, len(ev))]],
            "best_gap_M": best_gap_M,
            "best_gap_ratio": best_gap_val,
            "bestM_grouping": mb,
        }
        # Retain top-level M_used=4 fields identically for backward compatibility & explicit comparison
        entry.update(m4)
        lag_results.append(entry)

    return {
        "file": os.path.basename(path),
        "N": d["N"], "NA": d["NA"], "NB": d["NB"], "rho": d["rho"], "L": d["L"],
        "T": d["T"], "dt": d["dt"], "prod_steps": d["prod_steps"],
        "n_samples": d["n_samples"], "quench_fails": d["quench_fails"],
        "C2_verification": {
            "rc_v_err": d["rc_v_err"], "rc_f_err": d["rc_f_err"], "max_grad_err": d["max_grad_err"],
        },
        "equilibration_diagnostics": {
            "mean_E_per_N": d["mean_E_per_N"],
            "drift_E_per_N_half": d["drift_E_per_N_half"],
            "mean_psi6": d["mean_psi6"],
            "msd_total": d["msd_total"],
            "msd_lag_last": d["msd_lag_last"],
            "fs_lag_last": d["fs_lag_last"],
            "amorphous_check_psi6_lt_045": bool(d["mean_psi6"] < 0.45),
        },
        "is_occupancy_stats": is_stats,
        "top_K_mass_fraction": top_mass,
        "lag_scan": lag_results,
    }


def main() -> None:
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    files = sorted(f for f in os.listdir(data_dir) if f.startswith("ka2d_") and f.endswith(".json"))
    if not files:
        raise RuntimeError("No ka2d_*.json production files found in data/")
    runs = {}
    for fn in files:
        runs[fn[:-5]] = analyze_bmlj_file(os.path.join(data_dir, fn), M_target=4)

    out = {
        "theorem": "T5",
        "title": "System B (genuine smooth 2D periodic Kob-Andersen binary LJ glass-forming liquid): operational PCCA+ & PCR-3107 metabasin grouping and entropy estimation",
        "scope_note": "Small-system (finite-size) application demonstrating the full operational pipeline on a smooth classical glass-forming liquid; does not claim bulk thermodynamic-limit S_conf or resolve the Kauzmann transition.",
        "runs": runs,
        "status": "COMPUTED_AND_VERIFIED",
    }
    write_canonical_json(os.path.join(data_dir, "results_t5.json"), out)
    print(f"T5 OK: analyzed {len(runs)} KA2D runs: {list(runs.keys())}")


if __name__ == "__main__":
    main()
