# Development & Bug-Catch Log (`PC-2255`)

Chronological record of research, literature audit, mathematical derivations, caught bugs, and Slurm verification runs.

- **Prior-work & literature audit (2026-12-29):**
  - Audited live card `PC-2255` (`PC-002255`) and accepted submission `#3107` (`PCR-3107`, Qingyun Qian, `000bfb137f90d706e42b7263af930d50a1304e30`), including both revision rounds (`revision-1`, `revision-2`) and original check report. Confirmed `#3107` covers small-system killed-trajectory survival/TV testing, collision entropy `H_2` residual-mass bracket `[C_-, C_+ + u_+^2]`, and conditional `H_1` Hoeffding bracket, while leaving open: (a) polynomial-time spectral grouping replacing exponential `2^{|D|}` search, (b) sharp `(u, C_res, M_res)` `H_1` bounds and quadratic sample-complexity reduction, (c) Gaussian/Gamma PEL `H_1 - H_m` gaps & freezing transitions, and (d) application to any actual smooth glass-forming liquid.
  - Downloaded primary PDFs privately outside the repository and visually inspected rendered PNG pages of `arXiv:1902.07679` (pp. 5-7), `arXiv:cond-mat/0205283v2` (p. 2), `arXiv:2512.20792v1` (pp. 3-4), `arXiv:2605.29945v1` (pp. 2, 4), and `arXiv:2611.39626v1` (p. 3), plus text extraction of `arXiv:cond-mat/0209139`, `cond-mat/9906280`, `cond-mat/0210121`, and `2402.05081`.
  - **Caught & discarded unrelated search hits:** Initial arXiv ID guesses `0806.2775` (gravity), `1806.03835` (Dirac/Kerr-Newman), and `1909.06097` (lattice theory) were immediately deleted from the private cache upon inspecting page 1, before any analysis.
  - **Caught Crossref typo:** An automated web snippet printed `1.1.10.1109/18.959272` for Harremoes & Topsoe (2001); verified exact DOI `10.1109/18.959272` directly against Crossref API alongside all other cited DOIs.
- **Caught primary-source algebraic discrepancies (2026-12-29):**
  - Visually inspecting `arXiv:2512.20792v1` pp. 3-4 revealed: (i) `AUD-01` factor-of-2 error in Eq. (6) (`-sigma^2(1+b_v)/(2T)` vs exact `-sigma^2(1+b_v)/T`); (ii) `AUD-02` missing `1/sigma_e` prefactor in Eqs. (10)-(12); (iii) `AUD-03` non-real `W_{-1}` branch claim for `a < 0` (`alpha < 1`) in Eq. (14); and (iv) `AUD-04` inconsistency between Eq. (13)'s exact Gaussian limit and Eq. (6).
  - Reproduced `PCR-3107` review finding `AUD-05` (`proof.md` `eps=0.05, eta=0.10` vs `check.py` `0.90` survival / `0.20` TV).
- **Caught implementation bugs before compute submission (2026-12-29):**
  - **Minimum-image cutoff check:** Caught that 3D BMLJ `N=20` at `rho=1.2` gives `L/2 = 1.277 < r_c = 2.5` (and even `< 1.8`). Switched System B to 2D periodic binary Kob-Andersen (`KA2D`, 65:35, `rho=1.2`, `N=16` giving `L/2 = 1.826 > r_c = 1.8*sigma_AA`, with runtime `rc >= halfL` guard), using a `C^2`-smooth force-and-curvature-shifted LJ cutoff.
  - **Verify-script self-leak check:** Caught that literal path regexes in `verify.sh` would match `verify.sh` itself during `LEAK_HITS` scanning; split pattern segments so `LEAK_HITS=0` scans the entire repo including `verify.sh`.
  - **Exact `T1` Davis-Kahan sign check:** Verified `I - Lambda_fast >= (1 - lam_{M+1}) I` and `I - Lambda_slow <= (1 - lam_M) I` yield denominator `lam_M - lam_{M+1}` without requiring `P_tau >= 0`.
  - **Exact `T3` truncated vs untruncated Gaussian `s_m`:** Distinguished untruncated zero-crossing `T_K^{(m)} = sqrt(m)*T_K` from hard-wall truncated 2-replica condensation kink at `T_m^* = m*T_K` (`C^1` continuous, `d^2 s_m/d beta^2` jump `m^2 sigma^2/(m-1)`), reconciling `arXiv:2605.29945`'s same-`T_K` 1RSB statement with finite-breadth `H_1 - H_2` gaps.
  - **Pilot dry-run catches (2026-12-29):**
    - `T1`: `d3_lead_simp` hand-derivation caught `-(e0-e1)^2*(3-2r)/4` (replacing `-(e0-e1)^2*(1-r)`); bumped `p_intra` to `(1.40, 1.00, 0.80, 0.60)` and lowered `p_inter` to `(2e-4, 8e-5, 2e-5, 5e-6)` so all groups up to `K=96` satisfy `s_min_20 >= 0.95` and `max_row_tv <= 0.10`.
    - `T2`: Fixed SymPy `lam` sign assumption (`real=True` instead of `positive=True`) and explicit `flint.arb(flint.fmpq(...))` conversion.
    - `audit_literature.py`: Fixed `AUD-02` exponent `lam_g**a_g` (matching printed Eq. (10) so exact integral returns `sig_e`), `AUD-04` symbol reuse (`sp_lim`), and dynamic `AUD-09` overestimate percentage (`17.9%` at `N=20`).
- **Slurm pilot job `64172022` (packed in `64173461`, `RC=0`) physics catches (2026-12-29):**
  - `System A v1`: Overlapping `sigma=0.40` wells merged inside each metabasin (`min_U` repeated identically 3 times) and barriers `~7.5` (`13.6 k_B T` at `T=0.55`) trapped the trajectory in MB 0. Rebuilt as `System A v2` with broad MB envelopes (`sigma=0.72-0.85`) plus crisp sub-wells (`sigma=0.23-0.25`) and explicit `min_pair_dist >= 0.30` and `|grad| <= 1e-6` assertions (`asym` `K=8, mpd=0.786`, all 8 minima & 3 MBs visited; `sym` `K=6, mpd=0.772, pi=1/6`).
  - `KA2D v1` (`N=16`): Euler-Maruyama at `dt=0.002` hit the LJ repulsive-wall stability threshold (`k_eff * dt ~ 1.0`), producing `mean_E/N = +67.15` vs `U_IS/N = -0.85` (and `+37.36` bouncing in place at `T=0.50`). Reduced `dt` to `0.0003` (with `dx` cap `0.05` and soft overlap relaxation) and added explicit `excess_E_minus_UIS_per_N` harmonic-equipartition verification: at `T=0.65`, `excess = 0.587` (`dt=3e-4`) and `0.591` (`dt=1e-4`) vs `(1 - 1/16)*T = 0.609`!
- **Slurm production job `64173939` (packed in `64174599`, `RC=1` at T4 assertion) & fixes (2026-12-30):**
  - All 5 `System A v2` runs and all 6 `KA2D` `C^2`-smooth liquid runs completed cleanly (`35,000` FIRE quenches, `0` failures, `rc_v_err = 7.6e-17`, `rc_f_err = 8.0e-14`, `max_grad_err < 4e-7`, `psi6 = 0.193-0.228`, `fs_lag_last` decayed to `[-0.012, +0.009]`, equipartition satisfied within `0.005-0.028`).
  - Added BFS largest-connected-component safeguard in `reversible_P_from_counts()`, tuned T4 synthetic `P_nn` non-monotonic witness (`p_intra=0.08, p_leak=0.0001` -> `[False, False, True, False, False]`), fixed `parse_mid()` for Arb ball strings in `cross_check_cpp.py`, and guarded zero-row division in `prove_theorem_1.py` (`T1=2.22e-16, T2=0.00e+00, T3=4.44e-13`).
  - Verified `sysA_sym_T085` `S_MB - ln(3) = 1.97e-13` (12-digit JSON serialization rounding in `pi_exact`).
- **Slurm gate `64183787` (packed in `dbgPackF = 64184260`) catch (2026-12-30):**
  - All T1-T5, 0-warning C++17 diff, cross-check, and audit passed inside `verify.sh` Run 1; `tamper_tests.py` had a double-negative (`expect_fail` wrapping `assert proc.returncode != 0`) on `manifest_*` and `cpp_tamper`. Removed the double-negative so non-zero rejection codes are recorded directly.
- **Slurm gate `64184902` (packed in `dbgPackG = 64186634`) catch (2026-12-30):**
  - `manifest_modify`, `manifest_delete`, and `manifest_extra` passed; `manifest_pyc` caught that `make_manifest.py` skipped `__pycache__/` before scanning `*.pyc`. Updated `make_manifest.py` to reject `__pycache__` and `*.pyc` explicitly.




