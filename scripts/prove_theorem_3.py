"""Theorem 3: Exact Renyi-Shannon complexity gap, condensation kinks, and
universal near-T_K scaling in Gaussian vs Gamma PELs (auditing arXiv:2512.20792
and arXiv:2605.29945), plus the exact free-energy finite-difference identity.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _guard import enforce_no_optimize, fmt_arb, write_canonical_json

enforce_no_optimize()

import flint
import sympy as sp

flint.ctx.dps = 80


def verify_gaussian_pel() -> dict:
    """Exact untruncated and e_K-truncated Gaussian PEL Shannon and Renyi-m complexities."""
    s0, e0, sig, bt, m = sp.symbols("s0 e0 sig bt m", positive=True)
    e = sp.symbols("e", real=True)

    # Untruncated intensive Gaussian DOS: s_c(e) = s0 - (e - e0)^2 / (2*sig^2)
    # Saddle-point free energy: f(bt) = min_e [ e - s_c(e)/bt ]
    sc = s0 - (e - e0) ** 2 / (2 * sig**2)
    phi = e - sc / bt
    e_star = sp.solve(sp.Eq(sp.diff(phi, e), 0), e)[0]
    assert sp.simplify(e_star - (e0 - bt * sig**2)) == 0  # Note: factor of 1, NOT 1/2!

    lnZ1 = sp.simplify(sc.subs(e, e_star) - bt * e_star)
    assert sp.simplify(lnZ1 - (s0 - bt * e0 + bt**2 * sig**2 / 2)) == 0

    lnZm = sp.simplify(lnZ1.subs(bt, m * bt))
    s1 = sp.simplify(lnZ1 + bt * e_star)
    assert sp.simplify(s1 - (s0 - bt**2 * sig**2 / 2)) == 0

    sm_untrunc = sp.simplify((m * lnZ1 - lnZm) / (m - 1))
    assert sp.simplify(sm_untrunc - (s0 - m * bt**2 * sig**2 / 2)) == 0

    gap_untrunc = sp.simplify(s1 - sm_untrunc)
    assert sp.simplify(gap_untrunc - (m - 1) * bt**2 * sig**2 / 2) == 0

    # Universal free-energy finite-difference identity: s_m(bt) = m/(m-1) * bt * [f(m*bt) - f(bt)]
    f_bt = -lnZ1 / bt
    f_mbt = -lnZm / (m * bt)
    fd_rhs = sp.simplify(m / (m - 1) * bt * (f_mbt - f_bt))
    assert sp.simplify(fd_rhs - sm_untrunc) == 0
    lim_m1 = sp.limit(sm_untrunc, m, 1)
    assert sp.simplify(lim_m1 - s1) == 0

    # Untruncated zero-crossing temperatures: bt_K^(1) = sqrt(2*s0)/sig, bt_K^(m) = sqrt(2*s0/m)/sig
    btK = sp.sqrt(2 * s0) / sig
    eK = sp.simplify(e0 - sig * sp.sqrt(2 * s0))
    assert sp.simplify(sc.subs(e, eK)) == 0
    TK1 = 1 / btK
    TKm_untrunc = sp.simplify(1 / (btK / sp.sqrt(m)))
    assert sp.simplify(TKm_untrunc / TK1 - sp.sqrt(m)) == 0

    # Truncated Gaussian PEL (s_c(e) >= 0, hard wall at e = eK):
    # For m*bt >= btK (i.e. T <= m*T_K), Z_m freezes onto eK => lnZ_m = -m*bt*eK!
    lnZm_frozen = -m * bt * eK
    sm_frozen = sp.simplify((m * lnZ1 - lnZm_frozen) / (m - 1))
    sm_frozen_target = m / (m - 1) * sig**2 / 2 * (btK - bt) ** 2
    assert sp.simplify(sm_frozen - sm_frozen_target) == 0

    # Check continuity AND kink at bt = btK / m (T = m * T_K)!
    val_above = sp.simplify(sm_untrunc.subs(bt, btK / m))
    val_below = sp.simplify(sm_frozen.subs(bt, btK / m))
    assert sp.simplify(val_above - val_below) == 0
    # Derivative jump d s_m / d bt at bt = btK / m:
    d_above = sp.simplify(sp.diff(sm_untrunc, bt).subs(bt, btK / m))
    d_below = sp.simplify(sp.diff(sm_frozen, bt).subs(bt, btK / m))
    d_jump = sp.simplify(d_below - d_above)
    assert sp.simplify(d_jump) == 0  # C^1 continuous! Check 2nd derivative jump (2nd-order condensation transition!)
    d2_above = sp.simplify(sp.diff(sm_untrunc, bt, 2).subs(bt, btK / m))
    d2_below = sp.simplify(sp.diff(sm_frozen, bt, 2).subs(bt, btK / m))
    d2_jump = sp.simplify(d2_below - d2_above)
    assert sp.simplify(d2_jump - m**2 * sig**2 / (m - 1)) == 0

    # Verify exact near-T_K scaling: s1 linear in (T - T_K), s_m quadratic in (T - T_K)!
    # s1(T) = (sig^2 / 2) * (btK^2 - bt^2) ~ sig^2 * btK^3 * (T - T_K)
    # s_m(T) = (m/(m-1)) * (sig^2 / 2) * (btK - bt)^2 ~ (m/(m-1)) * (sig^2/2) * btK^4 * (T - T_K)^2
    T = sp.symbols("T", positive=True)
    TK_val = sp.symbols("TK", positive=True)
    s1_T = s1.subs({bt: 1 / T, s0: sig**2 / (2 * TK_val**2)})
    sm_T = sm_frozen_target.subs({bt: 1 / T, btK: 1 / TK_val})
    s1_ser = sp.series(s1_T, T, TK_val, 2).removeO()
    sm_ser = sp.series(sm_T, T, TK_val, 3).removeO()
    assert sp.simplify(s1_ser - sig**2 / TK_val**3 * (T - TK_val)) == 0
    assert sp.simplify(sm_ser - m / (m - 1) * sig**2 / (2 * TK_val**4) * (T - TK_val) ** 2) == 0

    return {
        "e_star_exact": str(e_star),
        "s1_formula": str(s1),
        "sm_untrunc_formula": str(sm_untrunc),
        "gap_untrunc_formula": str(gap_untrunc),
        "free_energy_fd_check": "0",
        "TKm_over_TK1_untrunc": str(sp.simplify(TKm_untrunc / TK1)),
        "sm_frozen_formula": str(sm_frozen_target),
        "condensation_bt": "btK / m (T = m * T_K)",
        "condensation_C1_jump": str(d_jump),
        "condensation_d2_jump": str(d2_jump),
        "near_TK_s1_leading": str(sp.simplify(s1_ser)),
        "near_TK_sm_leading": str(sp.simplify(sm_ser)),
    }


def verify_gamma_pel() -> dict:
    """Exact Gamma PEL (arXiv:2512.20792) Shannon, Renyi-m, gap, Gaussian limit,
    and exact Lambert-W branch proof for Eq. (14).
    """
    a0, sp_, u, m, s0 = sp.symbols("a0 sp_ u m s0", positive=True)
    # u = bt_eff * sp_ (dimensionless inverse temperature, bt_eff = beta*(1 + b_v))
    # Exact MGF of Gamma(alpha, scale=sp_): Z_1(bt) = exp(s0) * (1 + u)^{-a0}
    lnZ1 = s0 - a0 * sp.log(1 + u)
    lnZm = s0 - a0 * sp.log(1 + m * u)
    # Exact saddle-point energy above E_0: e_star - E_0 = -d(lnZ1)/d(bt) = a0 * sp_ / (1 + u)
    e_above = sp.simplify(-sp.diff(lnZ1, u) * sp_)
    assert sp.simplify(e_above - a0 * sp_ / (1 + u)) == 0

    s1 = sp.simplify(lnZ1 + (u / sp_) * e_above)
    assert sp.simplify(s1 - (s0 + a0 * (u / (1 + u) - sp.log(1 + u)))) == 0

    sm = sp.simplify((m * lnZ1 - lnZm) / (m - 1))
    gap = sp.simplify(s1 - sm)
    gap_target = a0 * (u / (1 + u) + sp.log((1 + u) / (1 + m * u)) / (m - 1))
    assert sp.simplify(gap - gap_target) == 0

    # Verify Gaussian limit: a0 = sig^2 / sp_^2, sp_ -> 0 (so u = bt*sp_ -> 0)
    sig, bt = sp.symbols("sig bt", positive=True)
    gap_lim = sp.limit(gap_target.subs({a0: sig**2 / sp_**2, u: bt * sp_}), sp_, 0)
    assert sp.simplify(gap_lim - (m - 1) * bt**2 * sig**2 / 2) == 0

    # Verify low-T saturation of Gamma gap (unlike Gaussian T^-2 divergence!):
    gap_m2 = gap_target.subs(m, 2)
    lim_lowT = sp.limit(gap_m2, u, sp.oo)
    assert sp.simplify(lim_lowT - a0 * (1 - sp.log(2))) == 0

    # Verify exact saddle-point energy formula Eq. (13) of arXiv:2512.20792 (with shape a0 -> alpha-1)
    # S_c(x) = S0 + (alpha-1)*ln(x) - x, x = (E - E0)/sp_
    # Maximize S_c - bt_eff * sp_ * x => (alpha-1)/x - 1 - u = 0 => x = (alpha-1)/(1+u) = (alpha-1)*T / (sp_*(1+bv) + T)
    alpha, bv, T = sp.symbols("alpha bv T", positive=True)
    x = sp.symbols("x", positive=True)
    Sc_x = s0 + (alpha - 1) * sp.log(x) - x
    x_star = sp.solve(sp.Eq(sp.diff(Sc_x - (1 + bv) * sp_ * x / T, x), 0), x)[0]
    eq13_rhs = (alpha - 1) * T / (sp_ * (1 + bv) + T)
    assert sp.simplify(x_star - eq13_rhs) == 0

    # Audit Eq. (14) Lambert-W branches at alpha = 2.5 (>1) vs alpha = 0.5 (<1)!
    # Root of S0 + (alpha-1)*ln(x) - x = 0:
    #   x = -(alpha-1) * W(-1/(alpha-1) * exp(-S0/(alpha-1)))
    S0_val = flint.arb("1.2")
    alpha_gt1 = flint.arb("2.5")
    arg_gt1 = -(1 / (alpha_gt1 - 1)) * (-S0_val / (alpha_gt1 - 1)).exp()
    assert float((-1 / flint.arb(1).exp()).upper()) < float(arg_gt1.lower()) and float(arg_gt1.upper()) < 0
    x_w0 = -(alpha_gt1 - 1) * flint.arb.lambertw(arg_gt1, branch=0)
    x_wm1 = -(alpha_gt1 - 1) * flint.arb.lambertw(arg_gt1, branch=-1)
    res_w0 = S0_val + (alpha_gt1 - 1) * x_w0.log() - x_w0
    res_wm1 = S0_val + (alpha_gt1 - 1) * x_wm1.log() - x_wm1
    assert float(abs(res_w0).upper()) < 1e-77
    assert float(abs(res_wm1).upper()) < 1e-77
    assert float(x_w0.upper()) < float((alpha_gt1 - 1).lower())  # low-E physical Kauzmann root!
    assert float(x_wm1.lower()) > float((alpha_gt1 - 1).upper())  # high-E upper root!

    # For alpha = 0.5 < 1, argument is POSITIVE: W_{-1} does NOT exist on the reals!
    alpha_lt1 = flint.arb("0.5")
    arg_lt1 = -(1 / (alpha_lt1 - 1)) * (-S0_val / (alpha_lt1 - 1)).exp()
    assert float(arg_lt1.lower()) > 0.0
    x_lt1_w0 = -(alpha_lt1 - 1) * flint.arb.lambertw(arg_lt1, branch=0)
    res_lt1 = S0_val + (alpha_lt1 - 1) * x_lt1_w0.log() - x_lt1_w0
    assert float(abs(res_lt1).upper()) < 1e-77
    assert float(x_lt1_w0.lower()) > 0.0

    # Numerical comparison curve: Gaussian vs Gamma (matching mean variance sig0^2 = a0 * sp_^2 = 0.5, s0 = 1.0)
    # Use a0 = 4.0 => sp_ = sqrt(0.5/4) = 0.35355..., and s0 = 1.0
    sig0_sq = flint.arb("0.5")
    s0_a = flint.arb("1.0")
    a0_a = flint.arb("4.0")
    sp_a = (sig0_sq / a0_a).sqrt()
    comparison = []
    # Gaussian T_K^(1) = sqrt(0.5 / 2) = 0.50, T_K^(2)_untrunc = sqrt(2)*0.50 = 0.7071
    for T_str in ("2.0", "1.2", "0.9", "0.75", "0.60", "0.52"):
        Ta = flint.arb(T_str)
        bta = 1 / Ta
        ua = bta * sp_a
        g_s1 = s0_a - bta**2 * sig0_sq / 2
        g_s2 = s0_a - bta**2 * sig0_sq
        g_gap = g_s1 - g_s2
        gam_s1 = s0_a + a0_a * (ua / (1 + ua) - (1 + ua).log())
        gam_s2 = s0_a + a0_a * (((1 + 2 * ua) / (1 + ua) ** 2).log())
        gam_gap = gam_s1 - gam_s2
        # Check exact truncated Gaussian s2 below T = 2*T_K = 1.0
        btK = (2 * s0_a).sqrt() / sig0_sq.sqrt()
        if float(bta.lower()) >= float((btK / 2).upper()):
            g_s2_trunc = sig0_sq * (btK - bta) ** 2
        else:
            g_s2_trunc = g_s2
        comparison.append({
            "T": T_str,
            "gauss_s1": fmt_arb(g_s1, 12),
            "gauss_s2_untrunc": fmt_arb(g_s2, 12),
            "gauss_s2_trunc": fmt_arb(g_s2_trunc, 12),
            "gauss_gap_untrunc": fmt_arb(g_gap, 12),
            "gamma_a4_s1": fmt_arb(gam_s1, 12),
            "gamma_a4_s2_untrunc": fmt_arb(gam_s2, 12),
            "gamma_a4_gap": fmt_arb(gam_gap, 12),
        })

    # Verify exact telescoping recovery of s_1 from s_2 via f(bt) - f(2*bt) = -(s_2(bt))/(2*bt)
    # Check on 6-level dyadic ladder bt, 2*bt, ..., 64*bt for Gaussian PEL (sig0=1, s0=10):
    bt0 = flint.arb("0.2")
    sig_t = flint.arb("1.0")
    s0_t = flint.arb("10.0")
    # f(bt) = -s0/bt + e0 - bt*sig^2/2 (set e0 = 0). Since s_2(bt) = 2*bt*[f(2*bt) - f(bt)],
    # telescoping gives f(2^L * bt0) - f(bt0) = sum_{l=0}^{L-1} s_2(2^l * bt0) / (2^{l+1} * bt0)!
    L_lad = 4
    lhs_tele = sum(
        (s0_t - (2**l * bt0) ** 2 * sig_t**2) / (2 ** (l + 1) * bt0)
        for l in range(L_lad)
    )
    f_exact = lambda b: -s0_t / b - b * sig_t**2 / 2
    rhs_tele = f_exact(2**L_lad * bt0) - f_exact(bt0)
    tele_err = abs(lhs_tele - rhs_tele)
    assert float(tele_err.upper()) < 1e-77

    # Also verify exact universal identity s_2 = 2*beta*(f(2*beta) - f(beta)) on discrete 5-state system
    Es = [flint.arb(x) for x in ("0.0", "0.7", "1.3", "2.1", "3.4")]
    b_d = flint.arb("0.8")
    Z1_d = sum((-b_d * e_i).exp() for e_i in Es)
    Z2_d = sum((-2 * b_d * e_i).exp() for e_i in Es)
    p_d = [(-b_d * e_i).exp() / Z1_d for e_i in Es]
    H2_d = -sum(p**2 for p in p_d).log()
    H2_fd = 2 * b_d * (-(Z2_d.log() / (2 * b_d)) - (-(Z1_d.log() / b_d)))
    fd_disc_err = abs(H2_d - H2_fd)
    assert float(fd_disc_err.upper()) < 1e-78

    return {
        "s1_gamma_formula": str(s1),
        "sm_gamma_formula": str(sm),
        "gap_gamma_formula": str(gap_target),
        "gaussian_limit_check": str(gap_lim),
        "low_T_gap_saturation_m2": str(lim_lowT),
        "eq13_saddle_check": "0",
        "eq14_branch_audit": {
            "alpha_gt1_2p5_arg": fmt_arb(arg_gt1, 14),
            "alpha_gt1_W0_lowE": fmt_arb(x_w0, 14),
            "alpha_gt1_Wm1_highE": fmt_arb(x_wm1, 14),
            "alpha_gt1_W0_residual_upper": f"{float(abs(res_w0).upper()):.3e}",
            "alpha_lt1_0p5_arg_positive": fmt_arb(arg_lt1, 14),
            "alpha_lt1_W0_unique_real_root": fmt_arb(x_lt1_w0, 14),
            "alpha_lt1_Wm1_exists_on_reals": False,
        },
        "telescoping_identity_err_upper": f"{float(tele_err.upper()):.3e}",
        "discrete_5state_fd_identity_err_upper": f"{float(fd_disc_err.upper()):.3e}",
        "gaussian_vs_gamma_curve": comparison,
    }


def main() -> None:
    g = verify_gaussian_pel()
    gam = verify_gamma_pel()
    out = {
        "theorem": "T3",
        "title": "Exact Renyi-Shannon complexity gap, condensation kink, and Lambert-W audit for Gaussian and Gamma PELs",
        "gaussian_pel": g,
        "gamma_pel": gam,
        "status": "PROVED_AND_VERIFIED",
    }
    write_canonical_json(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "results_t3.json"),
        out,
    )
    print(
        f"T3 OK: Gauss gap=(m-1)*bt^2*sig^2/2, Gamma sat=a0*(1-ln2), "
        f"alpha<1 arg={gam['eq14_branch_audit']['alpha_lt1_0p5_arg_positive']} (>0, no real W_-1), "
        f"tele_err<{gam['telescoping_identity_err_upper']}"
    )


if __name__ == "__main__":
    main()
