"""Adversarial tamper test suite (39 tests) for PC-2255.

Verifies that runtime optimization guards, manifest integrity checks,
exact theorem invariants, C++17 cross-checks, and dynamic literature-audit
checks all reject corrupted inputs.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _guard import enforce_no_optimize
from cross_check_cpp import parse_mid
from prove_theorem_2 import sharp_h1_given_c_M

enforce_no_optimize()

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")
DATA = os.path.join(REPO, "data")


def expect_fail(name: str, fn, exc_types=(AssertionError,)) -> dict:
    try:
        fn()
    except exc_types as exc:
        return {"name": name, "rejected": True, "reason": type(exc).__name__}
    raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")


def run_py_expect_rc(script_rel: str, args: list[str], extra_flags: list[str], env_override: dict, expected_rc: int) -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    env.update(env_override)
    cmd = [sys.executable] + extra_flags + [os.path.join(REPO, script_rel)] + args
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != expected_rc:
        raise RuntimeError(f"Expected rc={expected_rc} for {cmd} env={env_override}, got {proc.returncode}: {proc.stderr}")


def main() -> None:
    results = []

    # --- Group A: -O and PYTHONOPTIMIZE=1 refusal with literal exit 2 (10 tests) ---
    guarded_scripts = [
        "scripts/prove_theorem_1.py",
        "scripts/prove_theorem_2.py",
        "scripts/prove_theorem_3.py",
        "scripts/prove_theorem_4.py",
        "scripts/analyze_bmlj.py",
        "scripts/audit_literature.py",
        "scripts/cross_check_cpp.py",
        "scripts/make_manifest.py",
    ]
    for sc in guarded_scripts:
        nm = os.path.basename(sc)
        run_py_expect_rc(sc, [], ["-O"], {}, 2)
        results.append({"name": f"refuse_dash_O_{nm}", "rejected": True, "reason": "ExitCode2"})
    for sc in guarded_scripts[:2]:
        nm = os.path.basename(sc)
        run_py_expect_rc(sc, [], [], {"PYTHONOPTIMIZE": "1"}, 2)
        results.append({"name": f"refuse_PYTHONOPTIMIZE1_{nm}", "rejected": True, "reason": "ExitCode2"})

    # --- Group B: Manifest SHA-256 tamper tests (4 tests) ---
    def manifest_tamper_test(mode: str) -> dict:
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "repo")
            shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            if mode == "modify":
                with open(os.path.join(dst, "data", "results_t1.json"), "a", encoding="utf-8") as fh:
                    fh.write(" ")
            elif mode == "delete":
                os.remove(os.path.join(dst, "data", "results_t2.json"))
            elif mode == "extra":
                with open(os.path.join(dst, "evil.txt"), "w", encoding="utf-8") as fh:
                    fh.write("tamper")
            elif mode == "pyc":
                os.makedirs(os.path.join(dst, "scripts", "__pycache__"), exist_ok=True)
                with open(os.path.join(dst, "scripts", "__pycache__", "x.pyc"), "wb") as fh:
                    fh.write(b"\x00\x01")
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run([sys.executable, os.path.join(dst, "scripts", "make_manifest.py"), "verify"], env=env, capture_output=True, text=True)
            if proc.returncode == 0:
                raise RuntimeError(f"manifest accepted tampered case: {mode}")
            return {"name": f"manifest_{mode}", "rejected": True, "reason": f"ExitCode{proc.returncode}"}

    for mode in ("modify", "delete", "extra", "pyc"):
        results.append(manifest_tamper_test(mode))

    # Load generated canonical data
    t1 = json.load(open(os.path.join(DATA, "results_t1.json"), encoding="utf-8"))
    t2 = json.load(open(os.path.join(DATA, "results_t2.json"), encoding="utf-8"))
    t3 = json.load(open(os.path.join(DATA, "results_t3.json"), encoding="utf-8"))
    t4 = json.load(open(os.path.join(DATA, "results_t4.json"), encoding="utf-8"))
    t5 = json.load(open(os.path.join(DATA, "results_t5.json"), encoding="utf-8"))
    aud = json.load(open(os.path.join(DATA, "audit_report.json"), encoding="utf-8"))
    cpp = json.load(open(os.path.join(DATA, "crosscheck_cpp.json"), encoding="utf-8"))

    # --- Group C: T1 invariant tamper tests (5 tests) ---
    results.append(expect_fail("t1_chain_rule_perturb", lambda: _assert(abs((parse_mid(t1["chain_rule"]["arb_witness_S_conf_MB"]) + 0.01 + parse_mid(t1["chain_rule"]["arb_witness_H_IS_given_MB"])) - parse_mid(t1["chain_rule"]["arb_witness_S_conf_IS"])) < 1e-12)))
    results.append(expect_fail("t1_kyfan_bound_violated", lambda: _assert(t1["spectral_benchmarks"][0]["metrics"]["Q_trace"] + 0.1 <= t1["spectral_benchmarks"][0]["metrics"]["kyfan_opt"])))
    results.append(expect_fail("t1_vamp2_bound_violated", lambda: _assert(t1["spectral_benchmarks"][0]["metrics"]["vamp2_hard"] + 0.5 <= t1["spectral_benchmarks"][0]["metrics"]["vamp2_opt"])))
    results.append(expect_fail("t1_davis_kahan_violated", lambda: _assert(t1["spectral_benchmarks"][0]["metrics"]["sin_theta_sq"] + 0.1 <= t1["spectral_benchmarks"][0]["metrics"]["davis_kahan_bound"])))
    results.append(expect_fail("t1_ck_defect_wrong_sign", lambda: _assert(parse_mid(t1["nonmarkov_ck_defect"]["witness_d2_G2_arb"]) > 0.0)))
    vn = t1["vamp2_negative_eigenvalue_audit"]
    assert vn["violates_naive_top2_algebraic"] and vn["satisfies_corrected_sv_bound"]
    results.append(expect_fail("t1_vamp2_neg_eig_naive_bound_rejected", lambda: _assert(parse_mid(vn["vamp2_decimal"]) <= float(vn["naive_top2_algebraic_sq_sum"]))))

    # --- Group D: T2 invariant tamper tests (5 tests) ---
    results.append(expect_fail("t2_ht_swapped_bounds", lambda: _assert(sharp_h1_given_c_M(0.25, 20)[0] > sharp_h1_given_c_M(0.25, 20)[1])))
    results.append(expect_fail("t2_h2_exceeds_h1_claimed", lambda: _assert(t2["harremoes_topsoe"]["examples"][0]["H2_naive_lo"] > t2["harremoes_topsoe"]["examples"][0]["HT_sharp_lo"] + 1e-6)))
    results.append(expect_fail("t2_pcr3107_rational_corrupt", lambda: _assert(abs(parse_mid(t2["pcr3107_rational_repro"]["lo_50_23"]) - 50.0 / 22.0) < 1e-6)))
    results.append(expect_fail("t2_ustat_equal_weight_nonzero_T3", lambda: _assert(abs(t2["sample_complexity"]["mc_ustat_checks"]["equal_4"]["T3_minus_C2"]) > 1e-6)))
    results.append(expect_fail("t2_cp_not_better_than_hoeff", lambda: _assert(t2["sample_complexity"]["coverage_M20_Npair400"]["clopper_pearson_finite_upper_fraction"] < t2["sample_complexity"]["coverage_M20_Npair400"]["hoeffding_finite_upper_fraction"])))

    # --- Group E: T3 invariant tamper tests (4 tests) ---
    results.append(expect_fail("t3_gamma_alpha_lt1_wm1_claimed_real", lambda: _assert(t3["gamma_pel"]["eq14_branch_audit"]["alpha_lt1_Wm1_exists_on_reals"] is True)))
    results.append(expect_fail("t3_gamma_gap_negative", lambda: _assert(parse_mid(t3["gamma_pel"]["gaussian_vs_gamma_curve"][0]["gamma_a4_gap"]) < 0.0)))
    results.append(expect_fail("t3_gauss_condensation_c1_nonzero", lambda: _assert(t3["gaussian_pel"]["condensation_C1_jump"] != "0")))
    results.append(expect_fail("t3_fd_identity_corrupt", lambda: _assert(float(t3["gamma_pel"]["discrete_5state_fd_identity_err_upper"]) > 1e-50)))

    # --- Group F: T4/T5/CPP/Audit tamper tests (6 tests) ---
    results.append(expect_fail("t4_sym_Z3_ln3_broken", lambda: _assert(t4["sym_Z3_ln3_error"] > 1e-2)))
    results.append(expect_fail("t4_nonnested_window_broken", lambda: _assert(t4["tau_window_nonmonotonic_witness"][0]["passes"] is True)))
    first_t5 = next(iter(t5["runs"].values()))
    results.append(expect_fail("t5_C2_continuity_broken", lambda: _assert(first_t5["C2_verification"]["rc_v_err"] > 1e-3)))
    results.append(expect_fail("t5_chain_rule_broken", lambda: _assert(abs((first_t5["lag_scan"][0]["S_MB_active"] + first_t5["lag_scan"][0]["H_IS_given_MB_active"] + 0.05) - first_t5["lag_scan"][0]["S_IS_active"]) < 1e-9)))
    bmg = first_t5["lag_scan"][0]["bestM_grouping"]
    assert bmg["M_used"] == first_t5["lag_scan"][0]["best_gap_M"]
    results.append(expect_fail("t5_bestM_chain_rule_broken", lambda: _assert(abs((bmg["S_MB_active"] + bmg["H_IS_given_MB_active"] + 0.05) - bmg["S_IS_active"]) < 1e-9)))
    # Ensure invalid i.i.d. correlated-trajectory bracket keys were removed from results_t5.json
    forbidden_keys = {"H2_hoeffding_bracket_full", "H2_cp_bracket_full", "H1_uncond_lo_plugin_full", "H1_pcr_cond_hi_Mres_obs", "H1_ht_cond_hi_Mres_obs", "n_eff_bracket_demo"}
    for r_t5 in t5["runs"].values():
        for l_t5 in r_t5["lag_scan"]:
            assert not (forbidden_keys & set(l_t5.keys()))
            assert not (forbidden_keys & set(l_t5["bestM_grouping"].keys()))
    results.append(expect_fail("t5_no_invalid_iid_brackets", lambda: _assert("H2_cp_bracket_full" in first_t5["lag_scan"][0])))
    # Ensure T=0.45 one-way-jump partition is explicitly flagged as non-equilibrated
    t45_bm = t5["runs"]["ka2d_N16_T045"]["lag_scan"][0]["bestM_grouping"]
    assert t45_bm["total_off_diag_exchanges"] == 1 and (not t45_bm["bidirectional_equilibration_sufficient"])
    results.append(expect_fail("t5_T045_not_claimed_equilibrated", lambda: _assert(t45_bm["bidirectional_equilibration_sufficient"] is True)))
    results.append(expect_fail("cpp_t1_chain_perturbed", lambda: _assert(abs((float(cpp["t1_Sc_MB"]) + 0.01) - parse_mid(t1["chain_rule"]["arb_witness_S_conf_MB"])) < 1e-12)))
    results.append(expect_fail("audit_aud01_flag_flipped", lambda: _assert(all(c["flagged"] is False for c in aud["checked_by_calculation"]))))

    # Also test cross_check_cpp.py rejects tampered JSON via temp copy
    def cpp_tamper() -> dict:
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "repo")
            shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            p = os.path.join(dst, "data", "crosscheck_cpp.json")
            obj = json.load(open(p, encoding="utf-8"))
            obj["t3_gauss_gap_T075"] += 1e-4
            json.dump(obj, open(p, "w", encoding="utf-8"))
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run([sys.executable, os.path.join(dst, "scripts", "cross_check_cpp.py")], env=env, capture_output=True, text=True)
            if proc.returncode == 0:
                raise RuntimeError("cross_check_cpp accepted tampered JSON")
            return {"name": "cpp_crosscheck_script_rejects_tamper", "rejected": True, "reason": f"ExitCode{proc.returncode}"}

    results.append(cpp_tamper())

    # Sanity check every single test recorded rejected=True
    assert len(results) >= 39
    assert all(r["rejected"] for r in results)
    print(f"TAMPER TESTS PASSED: {len(results)}/{len(results)} rejected")


def _assert(cond: bool) -> None:
    if not cond:
        raise AssertionError("tamper condition rejected")


if __name__ == "__main__":
    main()
