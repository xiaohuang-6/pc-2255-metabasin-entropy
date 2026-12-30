"""Strict cross-check comparing zero-warning ISO C++17 outputs to Python/SymPy/Arb."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _guard import enforce_no_optimize, write_canonical_json

enforce_no_optimize()


def parse_mid(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s.startswith("[") and "+/-" in s:
        return float(s[1:].split("+/-")[0].strip())
    return float(s)


def main() -> None:
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    cpp = json.load(open(os.path.join(data_dir, "crosscheck_cpp.json"), encoding="utf-8"))
    t1 = json.load(open(os.path.join(data_dir, "results_t1.json"), encoding="utf-8"))
    t2 = json.load(open(os.path.join(data_dir, "results_t2.json"), encoding="utf-8"))
    t3 = json.load(open(os.path.join(data_dir, "results_t3.json"), encoding="utf-8"))

    # T1 checks
    e_t1_chain = parse_mid(cpp["t1_chain_err"])
    e_t1_scis = abs(parse_mid(cpp["t1_Sc_IS"]) - parse_mid(t1["chain_rule"]["arb_witness_S_conf_IS"]))
    e_t1_scmb = abs(parse_mid(cpp["t1_Sc_MB"]) - parse_mid(t1["chain_rule"]["arb_witness_S_conf_MB"]))
    e_t1_ck = abs(parse_mid(cpp["t1_ck_d2_G2"]) - parse_mid(t1["nonmarkov_ck_defect"]["witness_d2_G2_arb"]))
    t1_max = max(e_t1_chain, e_t1_scis, e_t1_scmb, e_t1_ck, parse_mid(cpp["t1_ck_err"]))

    # T2 checks
    demo = t2["harremoes_topsoe"]["residual_tightening_demo_u010_M20_cr00025"]
    e_t2_lo = abs(parse_mid(cpp["t2_ht_res_lo"]) - parse_mid(demo["HT_res_H1_lower"]))
    e_t2_hi = abs(parse_mid(cpp["t2_ht_res_hi"]) - parse_mid(demo["HT_res_H1_upper"]))
    e_t2_var = abs(parse_mid(cpp["t2_ustat_var_unequal_N60"]) - parse_mid(t2["sample_complexity"]["mc_ustat_checks"]["unequal_4"]["var_exact"]))
    t2_max = max(e_t2_lo, e_t2_hi, e_t2_var)

    # T3 checks
    ba = t3["gamma_pel"]["eq14_branch_audit"]
    e_t3_w0 = abs(parse_mid(cpp["t3_gamma_gt1_W0"]) - parse_mid(ba["alpha_gt1_W0_lowE"]))
    e_t3_wm1 = abs(parse_mid(cpp["t3_gamma_gt1_Wm1"]) - parse_mid(ba["alpha_gt1_Wm1_highE"]))
    e_t3_lt = abs(parse_mid(cpp["t3_gamma_lt1_W0"]) - parse_mid(ba["alpha_lt1_W0_unique_real_root"]))
    row_075 = [r for r in t3["gamma_pel"]["gaussian_vs_gamma_curve"] if r["T"] == "0.75"][0]
    e_t3_gg = abs(parse_mid(cpp["t3_gauss_gap_T075"]) - parse_mid(row_075["gauss_gap_untrunc"]))
    e_t3_gam = abs(parse_mid(cpp["t3_gamma_a4_gap_T075"]) - parse_mid(row_075["gamma_a4_gap"]))
    t3_max = max(e_t3_w0, e_t3_wm1, e_t3_lt, e_t3_gg, e_t3_gam)

    assert t1_max < 1e-13, f"T1 mismatch: {t1_max}"
    assert t2_max < 1e-12, f"T2 mismatch: {t2_max}"
    assert t3_max < 1e-11, f"T3 mismatch: {t3_max}"

    summary = {
        "T1_max_abs_err": float(t1_max),
        "T2_max_abs_err": float(t2_max),
        "T3_max_abs_err": float(t3_max),
        "all_pass": True,
    }
    write_canonical_json(os.path.join(data_dir, "crosscheck_summary.json"), summary)
    print(f"CPP17 CROSSCHECK OK: T1={t1_max:.2e}, T2={t2_max:.2e}, T3={t3_max:.2e}")


if __name__ == "__main__":
    main()
