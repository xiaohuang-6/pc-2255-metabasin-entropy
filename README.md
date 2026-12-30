# PC-2255 — Metabasin Spectral Grouping, Sharp $(H_1, H_2)$ Entropy Bounds, PEL Complexity Gaps, and Smooth `KA2D` Liquid Benchmark

Partial result toward **OpenRSI Physics Commons `PC-2255`** (*Enumeration of potential-energy metabasins to define configurational entropy in glass-formers*), building explicitly on accepted submission **`#3107` (`PCR-3107`, Qingyun Qian, 2026-12-19)**.

## Contents

- `proof.md` — Complete mathematical statements, proofs, quantitative results, and honest open/finite-size scoping across Theorems 1–5 and the dynamic primary-source PDF audit.
- `log.md` — Chronological development and bug-catch log (including caught primary-source discrepancies in `arXiv:2512.20792v1`, `System A v1` merged-well fix, and `KA2D v1` Euler–Maruyama stiffness fix).
- `scripts/`:
  - `_guard.py` — Runtime optimization guard (refuses `-O` / `PYTHONOPTIMIZE` with exit code `2`) and canonical JSON helpers.
  - `prove_theorem_1.py` — Exact entropy chain rule, Ky Fan / general singular-value VAMP-2 / Davis–Kahan–Ky-Fan bounds (including `#14621` rev-1 negative-eigenvalue counterexample), Dirichlet-killed QSD bridge, exact 3-state non-Markovian Chapman–Kolmogorov defect, and $O(K^3)$ PCCA+ benchmark up to $K=96$.
  - `prove_theorem_2.py` — Unconditional $H_1$ impossibility theorem without $M_{\mathrm{res}}$, sharp Harremoës–Topsøe $(u, C_{\mathrm{res}}, M_{\mathrm{res}})$ bounds (`3.652×` oracle exact-`c_r`; `1.000×` unconstrained; `1.763×` with `N_pair=5000` CP `c_r` interval), Clopper–Pearson $\Omega(e^{H_2})$ (`186.3×` speedup at $H_2=8$), exact U-statistic variance ($\Omega(e^{H_2/2})$ equal-weight), and bias-corrected equal-weight estimators.
  - `prove_theorem_3.py` — Universal free-energy finite-difference identity, Gaussian (untruncated vs. $e_K$-truncated condensation kink at $T=mT_K$) and Gamma PEL Rényi–Shannon gaps, and Lambert-$W$ branch audit.
  - `prove_theorem_4.py` — System A (smooth 2D periodic 8-well triple-metabasin + $Z_3$ equal-weight `ln 3` control) exact-vs-MD PCCA+ and bracket analysis, plus non-monotonic $\tau$-window witness.
  - `analyze_bmlj.py` — System B (genuine $C^2$-smooth 2D periodic 65:35 binary Kob–Andersen liquid `KA2D`, $N=16, 20$, `35,000` quenches, `0` failures) operational metabasin diagnostic analysis reporting raw directed exchange counts and explicit non-equilibrated status (with invalid i.i.d. correlated-trajectory brackets removed), separating IS-level metrics from both `bestM_grouping` and fixed `M_used=4` groupings.
  - `cross_check_cpp.py` — Strict verification of zero-warning ISO C++17 outputs against SymPy/80-dps Arb.
  - `audit_literature.py` — Dynamic primary-source printed-PDF audit (`10` `checked_by_calculation`, `6` flagged, `15` `manual_reading_only`, zero hardcoded booleans).
  - `tamper_tests.py` — `39`-test adversarial tamper suite.
  - `make_manifest.py` — SHA-256 `manifest.json` writer/verifier.
- `cpp/`:
  - `crosscheck.cpp` — Zero-dependency ISO C++17 cross-check of T1/T2/T3 (including Halley Lambert-$W_0/W_{-1}$ and Harremoës–Topsøe solver).
  - `system_a_2d.cpp` — Smooth periodic 2D 8-well triple-metabasin & $Z_3$ symmetric potential simulator.
  - `bmlj_2d_metabasin.cpp` — $C^2$-smooth force-and-curvature-shifted 2D binary Kob–Andersen LJ simulator with damped-FIRE quenching, canonical `(AA,AB,BB)` distance-spectrum symmetry quotient, and equilibration diagnostics (`MSD`, $F_s$, $|\psi_6|$, $\langle E - U_{\mathrm{IS}}\rangle/N$).
- `data/` — Canonical deterministic JSON outputs (`results_t1..t5.json`, `crosscheck_cpp.json`, `crosscheck_summary.json`, `audit_report.json`, `sysA_*.json`, `ka2d_*.json`).
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log.
- `manifest.json` — SHA-256 integrity manifest.
- `verify.sh` — Full self-verification script.

## Reproduce

```bash
bash verify.sh
```

Requires `python3` (with `sympy`, `python-flint`, `numpy`, `scipy`) and `g++` supporting `-std=c++17`. Compiles all C++17 sources in a temporary directory with `-std=c++17 -O2 -Wall -Wextra -Werror`, re-runs T1–T5, C++17 cross-check, dynamic PDF audit, `39/39` tamper tests, SHA-256 manifest verification, `-O` / `PYTHONOPTIMIZE=1` exit-`2` refusal checks, `PYC_COUNT=0`, and `LEAK_HITS=0`.

## Licensing

Text and data: **CC BY 4.0**. Code: **Apache-2.0**. No third-party PDFs or `.tex` sources are redistributed.
