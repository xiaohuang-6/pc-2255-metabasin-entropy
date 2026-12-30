# Certified Spectral Grouping, Sharp $(H_1, H_2)$ Bounds, PEL Complexity Gaps, and Smooth Glass-Former Benchmark for `PC-2255`

**Scope and status:** This submission is a **partial result** toward **PC-2255** (*Enumeration of potential-energy metabasins to define configurational entropy in glass-formers*), building explicitly on accepted community submission **`#3107` (`PCR-3107`, Qingyun Qian, 2026-12-19, commit `000bfb137f90d706e42b7263af930d50a1304e30`)**. It does **not** solve the bulk thermodynamic-limit ($N \to \infty$) enumeration of metabasins or resolve the finite-dimensional Kauzmann transition; those remain strictly **open**.

---

## Theorem 1 — Exact Coarse-Graining Chain Rule, Spectral–VAMP-2 Metastability Bounds, QSD Bridge, and $O(K^3)$ PCCA+ Grouping

Let $\{B_i\}_{i=1}^K$ be the inherent-structure (IS) basins of a smooth potential $U$ with canonical partition functions $Z_i = \int_{B_i} e^{-\beta U(x)}\,dx$, Boltzmann weights $\pi_i = Z_i / Z$, and vibrational entropies $S_{\mathrm{vib}}(i)$ (with $k_B = 1$). For any partition $\mathcal{G} = \{G_1, \dots, G_M\}$ of $\{1,\dots,K\}$, set $Z_G = \sum_{i\in G} Z_i$, $p_G = Z_G/Z$, $F_G = -\beta^{-1}\ln Z_G$, and $S_{\mathrm{intra}}(G) = -\sum_{i\in G}(\pi_i/p_G)\ln(\pi_i/p_G)$.

1. **Exact entropy chain rule and free-energy weighting** (connecting `arXiv:1902.07679` Eqs. (14)–(19) and `arXiv:2611.39626` Eqs. (2)–(3)):
   $$S_{\mathrm{tot}} = S_{\mathrm{conf}}^{\mathrm{IS}} + \sum_{i=1}^K \pi_i S_{\mathrm{vib}}(i) = \underbrace{-\sum_{G=1}^M p_G \ln p_G}_{S_{\mathrm{conf}}^{\mathrm{MB}}(\mathcal{G})} + \sum_{G=1}^M p_G\bigl(S_{\mathrm{intra}}(G) + \bar S_{\mathrm{vib}}(G)\bigr),$$
   with $F_G = \langle F_i\rangle_{i\in G} - T S_{\mathrm{intra}}(G)$ and $S_{\mathrm{conf}}^{\mathrm{MB}}(\mathcal{G}) = S_{\mathrm{conf}}^{\mathrm{IS}} - H(\mathrm{IS}\mid\mathrm{MB}) \le S_{\mathrm{conf}}^{\mathrm{IS}}$. When $p_G = 1/M$, $S_{\mathrm{conf}}^{\mathrm{MB}} = \ln M$ identically. Verified symbolically (`SymPy 1.14.0`, exact `0`) and at 80-dps Arb (`python-flint 0.9.0`, error `< 1.235e-79`), and cross-checked in ISO C++17 (`err = 0`).

2. **Reversible spectral / Ky Fan / VAMP-2 / Davis–Kahan metastability bounds:** Let $P_\tau$ be a $\pi$-reversible lag-$\tau$ transition matrix ($\pi_i P_{ij} = \pi_j P_{ji}$) with eigenvalues $1 = \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_K > -1$ and orthonormal eigenfunctions $\phi_k$ in $L^2(\pi)$. Put $\psi_G = \mathbf{1}_G / \sqrt{\pi(G)}$, $V_{\mathrm{ind}} = [\psi_{G_1}, \dots, \psi_{G_M}]$, $V_{\mathrm{slow}} = [\phi_1, \dots, \phi_M]$, and $s_G(\tau) = \langle \psi_G, P_\tau \psi_G \rangle_\pi$. Then:
   - **Ky Fan survival trace bound:** $\sum_{k=K-M+1}^K \lambda_k \le Q(\mathcal{G}, \tau) := \sum_{G=1}^M s_G(\tau) \le \sum_{k=1}^M \lambda_k$.
   - **VAMP-2 bound** (relating directly to `arXiv:2611.39626`): let $\sigma_{(1)} \ge \sigma_{(2)} \ge \dots \ge \sigma_{(K)} \ge 0$ be the singular values of $\tilde P_\tau = D_\pi^{1/2} P_\tau D_\pi^{-1/2}$ (i.e., $|\lambda_k|$ sorted in descending order). By the Eckart–Young–Mirsky / Ky Fan theorem for rank-$M$ projections,
     $$\mathrm{VAMP\text{-}2}(\mathcal{G},\tau) := \sum_{G,H=1}^M \frac{\bigl(\sum_{i\in G, j\in H}\pi_i P_{ij}\bigr)^2}{\pi(G)\pi(H)} \le \sum_{k=1}^M \sigma_{(k)}^2 = \max_{|I|=M} \sum_{k\in I} \lambda_k^2,$$
     with Cauchy–Schwarz floor $Q(\mathcal{G},\tau)^2 / M$. This reduces to $\sum_{k=1}^M \lambda_k^2$ (the $M$ algebraically largest eigenvalues) **when $P_\tau \succeq 0$** (e.g., overdamped Langevin semigroups $P_\tau = e^{\tau L}$ or $P_{2\tau} = P_\tau^2$). When $P_\tau$ has negative eigenvalues, summing only the algebraically largest $\lambda_k^2$ fails: on the exact doubly stochastic counterexample $P = J/3 - \frac{3}{10} v v^\top$ with $v = (1, -1, 0)/\sqrt{2}$ (eigenvalues $1, 0, -\frac{3}{10}$) and partition $\{\{1\}, \{2, 3\}\}$ (flagged in `#14621` revision-1 review), SymPy and 80-dps Arb verify $\mathrm{VAMP\text{-}2} = \frac{1681}{1600} = 1.050625 > 1^2 + 0^2 = 1$, while the general singular-value bound holds: $1.050625 \le 1^2 + (-0.3)^2 = \frac{109}{100} = 1.09$.
   - **Exact Davis–Kahan–Ky-Fan subspace alignment** (uses algebraic ordering $\lambda_1 \ge \dots \ge \lambda_K$; no $P_\tau \succeq 0$ assumption required): writing $V_{\mathrm{ind}} = V_{\mathrm{slow}} A + V_{\mathrm{fast}} B$ with $A^\top A + B^\top B = I_M$, since $I - \Lambda_{\mathrm{fast}} \succeq (1-\lambda_{M+1})I$ and $I - \Lambda_{\mathrm{slow}} \preceq (1-\lambda_M)I$ with $\mathrm{Tr}(I_M - AA^\top) = \|B\|_F^2 = \|\sin\Theta(V_{\mathrm{ind}}, V_{\mathrm{slow}})\|_F^2$,
     $$\|\sin\Theta(V_{\mathrm{ind}}, V_{\mathrm{slow}})\|_F^2 \le \frac{\sum_{k=1}^M \lambda_k - \sum_{G=1}^M s_G(\tau)}{\lambda_M - \lambda_{M+1}}.$$

3. **Dirichlet-killed QSD bridge to `PCR-3107` and exact non-Markovian defect:** For the restricted substochastic matrix $P_G = (P_{ij})_{i,j\in G}$ with Perron eigenvalue $\rho_1(G)$ and normalized eigenvector $u_1$ in $L^2(\pi|_G)$, the equilibrium-weighted $k$-step survival satisfies (for even $k$)
   $$\langle \mathbf{1}_G, u_1 \rangle_{\pi|_G}^2\,\rho_1(G)^k \le s_{\pi|_G}(k\tau) \le \rho_1(G)^k.$$
   Moreover, for the symmetric doubly stochastic 3-state reversible chain with internal mixing rate $r$ and leak rates $e_0, e_1$ from $G = \{0, 1\}$ to $\{2\}$, SymPy proves the exact Chapman–Kolmogorov defect of the lumped 2-state process:
   $$\Delta_{\mathrm{CK}}^{(2)}(G, 2) = -\frac{(e_0 - e_1)^2}{4}, \qquad \Delta_{\mathrm{CK}}^{(3)}(G, 2) = -\frac{3 - 2r}{4}(e_0 - e_1)^2 + \mathcal{O}(e^3),$$
   vanishing iff $e_0 = e_1$ (strong lumpability). Witness at $(r, e_0, e_1) = (0.25, 0.04, 0.002)$: $\Delta_{\mathrm{CK}}^{(2)}(G,2) = -3.61\times 10^{-4}$ (C++17 error `7.16e-18`).

4. **Polynomial-time $O(K^3)$ PCCA+ grouping vs. $O(2^K)$ exhaustive search:** Deuflhard–Weber inner-simplex PCCA+ recovers **100%** of planted unequal-weight hierarchical metabasins across $K \in \{12, 24, 48, 96\}$ ($M \in \{3, 4, 5, 6\}$; $2^{96} \approx 7.9\times 10^{28}$ subsets intractable for `PCR-3107`), with every recovered group simultaneously passing `PCR-3107`'s strict survival/TV criterion ($s_{\min}(20\tau) \ge 0.9826$, $\max\mathrm{TV} \le 0.0508$) and tight subspace alignment ($\|\sin\Theta\|_F^2 = 2.65\times 10^{-10}$ vs bound $2.66\times 10^{-10}$ at $K=96$).

---

## Theorem 2 — Unconditional $H_1$ Impossibility, Sharp Harremoës–Topsøe Completion Bounds, and Quadratic Sample-Complexity Reduction

1. **Unconditional impossibility without $M_{\mathrm{res}}$ (or tail constraint):** For any unassigned mass $u > 0$ and residual collision sum $0 < c_r < u^2$, the explicit $M$-atom family
   $$q^{(M)} = \Bigl(\sqrt{c_r},\,\frac{u - \sqrt{c_r}}{M-1},\,\dots,\,\frac{u - \sqrt{c_r}}{M-1}\Bigr)$$
   satisfies $\sum_a q_a^{(M)} = u$, $\lim_{M\to\infty}\sum_a (q_a^{(M)})^2 = c_r$, and $\lim_{M\to\infty} H_1(q^{(M)}) = +\infty$. At $(u, c_r, M) = (0.10, 0.0025, 10^6)$, Arb certifies $c_{\mathrm{actual}} = 0.0025000025$ and $H_1 = 0.990349$. Thus no distribution-free finite upper bound on $H_1$ exists from $(u, C_{\mathrm{res}})$ alone, proving rigorously why `PCR-3107` required $M_{\mathrm{res}}$ for $H_1$ whereas $H_2$ did not.

2. **Sharp Harremoës–Topsøe (2001) KKT bounds given $(u, C_{\mathrm{res}}, M_{\mathrm{res}})$:** Writing $L(q) = -\sum_a q_a\ln q_a - \lambda\sum_a q_a^2 - \mu\sum_a q_a$, the second derivative $f''(x) = -1/x - 2\lambda$ vanishes at most once on $(0,\infty)$ (at $x^* = -1/(2\lambda)$ for $\lambda < 0$). Hence every constrained extremum of $H(\tilde q)$ ($\tilde q = q/u \in \Delta_{M_{\mathrm{res}}}$, $\sum \tilde q_a^2 = \tilde c$) takes at most two distinct positive values. Across `2,400` random Dirichlet vectors ($M \in \{3, 5, 10, 20\}$) plus SLSQP cross-check, our sharp two-point solver brackets every vector cleanly and strictly tightens `PCR-3107`'s bounds. At $(u, M_{\mathrm{res}}, c_r) = (0.10, 20, 0.0025)$ ($\tilde c = 0.25$):
   - `PCR-3107`: $H_{\mathrm{res}} \in [0.230259,\, 0.529832]$ (width `0.299573`),
   - **Sharp Harremoës–Topsøe**: $H_{\mathrm{res}} \in [0.368888,\, 0.450910]$ (width `0.082022`, **`3.652×` narrower**; matches ISO C++17 to machine precision).

3. **Quadratic sample-complexity reduction and exact U-statistic variance:** Replacing `PCR-3107`'s Hoeffding collision CI ($r = \sqrt{\ln(4/\alpha)/(2N_{\mathrm{pair}})}$, requiring $N_{\mathrm{pair}} = \Omega(e^{2H_2})$ to certify $C_- > 0$) by exact Clopper–Pearson / multiplicative Chernoff binomial bounds lowers pair complexity to **$N_{\mathrm{pair}} = \Omega(e^{H_2}\ln(1/\alpha))$**: at $H_2 = 8$ nats ($95\%$ two-sided), `104,502` vs `19,469,587` pairs (**`186.3×` speedup**). Over `1,000` seeded trials at $M=20$ equal weights and $N_{\mathrm{pair}}=400$: Clopper–Pearson achieves `95.9%` coverage with **`100.0%` finite upper bounds** (mean width `0.917`), vs Hoeffding's **`2.0%` finite upper bounds** (mean width `4.384`). For the unbiased one-sample U-statistic $\hat C_U = \frac{2}{N(N-1)}\sum_{i<j}\mathbf{1}[G_i = G_j]$, SymPy derives the exact variance
   $$\mathrm{Var}(\hat C_U) = \frac{4(N-2)}{N(N-1)}(T_3 - C^2) + \frac{2}{N(N-1)}(C - C^2), \qquad T_3 = \sum_G p_G^3.$$
   For equal weights ($p_G = 1/M$), $T_3 - C^2 \equiv 0$, yielding birthday scaling $N = \Omega(e^{H_2/2})$ single draws (`458` draws at $H_2 = 8$ nats). Point estimators (Miller–Madow, Chao–Shen) reduce small-sample bias on equal-weight $M=20$ ($N=60$: plug-in `-0.1733`, MM `-0.0227`, CS `-0.0077`) but carry no distribution-free coverage guarantee and are kept strictly separate from certified brackets.

---

## Theorem 3 — Exact Rényi–Shannon Gap, 2-Replica Condensation Kink, and Gamma PEL Audit

1. **Universal free-energy finite-difference identity:** For any canonical spectrum $Z_m(\beta) = Z_1(m\beta)$ and $f(\beta) = -\frac{1}{N\beta}\ln Z_1(\beta)$,
   $$s_m^{\mathrm{R\acute{e}nyi}}(\beta) = \frac{m}{m-1}\,\beta\bigl[f(m\beta) - f(\beta)\bigr] \xrightarrow{m\to 1} s_1(\beta),$$
   verified symbolically and to `< 6.706e-79` on a 4-level dyadic telescoping ladder (and `< 1e-78` on a 5-state discrete spectrum).

2. **Gaussian PEL (untruncated vs. $e_K$-truncated):** For $s_c(e) = s_0 - (e - e_0)^2/(2\sigma^2)$ with exact saddle $e^*(\beta) = e_0 - \beta\sigma^2$ (note factor of `1`, not `1/2`; see `AUD-01`):
   - Untruncated ($T > m T_K$): $s_1 = s_0 - \frac{1}{2}\beta^2\sigma^2$, $s_m = s_0 - \frac{m}{2}\beta^2\sigma^2$, exact gap $\Delta_m = \frac{m-1}{2}\beta^2\sigma^2$, premature zero crossing at $T_K^{(m)} = \sqrt{m}\,T_K$.
   - Hard-wall truncated at $e_K = e_0 - \sigma\sqrt{2s_0}$ ($s_c(e_K) = 0$): for $T \le m T_K$ ($\beta \ge \beta_K/m$), $Z_m$ freezes onto $e_K$, giving $s_m = \frac{m}{m-1}\frac{\sigma^2}{2}(\beta_K - \beta)^2$. This joins $C^1$-continuously at $T_m^* = m T_K$ with second-derivative jump $\Delta(\partial_\beta^2 s_m) = \frac{m^2\sigma^2}{m-1}$ (2nd-order condensation transition) and vanishes **quadratically** $\propto (T - T_K)^2$ at the **exact same $T_K$** where $s_1 \propto (T - T_K)$ vanishes linearly — reconciling `arXiv:2605.29945`'s same-$T_K$ 1RSB statement with finite-breadth $H_1 - H_2$ gaps.

3. **Gamma PEL (`arXiv:2512.20792`) exact gap and Lambert-$W$ branch proof:** For shape $\alpha_0$, scale $\sigma_+$, and $u = \beta_{\mathrm{eff}}\sigma_+$:
   $$s_1 = s_0 + \alpha_0\Bigl[\frac{u}{1+u} - \ln(1+u)\Bigr], \quad s_m = s_0 + \alpha_0\ln\frac{(1+u)^{m/(m-1)}}{(1+mu)^{1/(m-1)}}, \quad \Delta_m = \alpha_0\Bigl[\frac{u}{1+u} + \frac{1}{m-1}\ln\frac{1+u}{1+mu}\Bigr].$$
   SymPy verifies $\Delta_m \to \frac{m-1}{2}\beta_{\mathrm{eff}}^2\sigma^2$ in the Gaussian limit ($\alpha_0 = \sigma^2/\sigma_+^2 \to \infty$, $\sigma_+ \to 0$) and low-$T$ saturation $\Delta_2 \to \alpha_0(1 - \ln 2)$ (instead of Gaussian $T^{-2}$ divergence). At $\alpha = 2.5 > 1$, $S_0 = 1.2$, the argument of $W$ in Eq. (14) is `-0.299553`, giving both low-$E$ root $W_0 \mapsto x = 0.731964$ (residual `< 4.918e-80`) and high-$E$ root $W_{-1} \mapsto x = 2.677103$. At $\alpha = 0.5 < 1$ ($a < 0$), the argument is **`+22.046353 > 0`**, where **$W_{-1}$ has no real branch** and $W_0 \mapsto x = 1.136169$ is the unique real root (`AUD-03`).

---

## Theorem 4 — System A: Smooth 2D Periodic 8-Well Triple-Metabasin Benchmark & $Z_3$ Equal-Weight Control

On the $C^\infty$ periodic 2D landscape (`cpp/system_a_2d.cpp`, 3 broad Gaussian funnels with 8 strictly distinct sub-wells, `min_pair_dist = 0.786`, `max_grad_err = 1.5e-9`, `unknown_quenches = 0`, exact $120\times 120$ partition functions):
- **Equal-weight $Z_3$ control** (`K = 6, M = 3`): $S_{\mathrm{conf}}^{\mathrm{MB}} = 1.0986122886683$ vs $\ln 3 = 1.0986122886681$ (`err = 1.97e-13`, from 12-digit JSON serialization).
- **Exact PCCA+ recovery across all 7 lag times** (`lag = 1, 2, 4, 8, 16, 32, 64`) in all 5 runs (`35/35` exact recoveries: `T = 0.65, 0.85, 1.10`, `T = 0.85` at `dt/2 = 0.002`, and `sym T = 0.85`). Time-step convergence at `T = 0.85` (`dt = 0.004` vs `0.002`): $\mathrm{TV}(p_G) = 0.0153$.
- **Sharp Harremoës–Topsøe coverage ($N = 1200$):** `4/5` runs strictly cover $S_{\mathrm{MB}}$ inside the 95% bracket (e.g., `T = 0.85`: exact `1.0316`, HT `[0.9029, 1.0667]`; `T = 0.65`: exact `0.9744`, HT `[0.7934, 1.0122]`; `T = 1.10`: exact `1.0618`, HT `[0.9559, 1.0986]`), and the symmetric control sits at the exact `1.97e-13` serialization edge (`HT_hi = ln 3`).
- **Timescale dependence & non-monotonicity:** At `T = 0.85`, moderate timescale separation (`gapR = 3.00–3.30`) allows PCCA+ to recover all 3 metabasins across all 7 lags while `PCR-3107`'s strict $(k=20, \epsilon=0.05, \eta=0.10)$ box test fails `7/7` lags (`s_min` decays from `0.357` to `0.000`, `max_tv` decays from `0.825` to `0.042`). On the exact 3-state witness `P_nn` (`p_intra = 0.08, p_leak = 0.0001`), `PCR-3107`'s pass flags follow `[False, False, True, False, False]` across `tau = [1, 10, 20, 40, 80]`: short $\tau$ fails TV (`0.840, 0.175 > 0.10`), intermediate `tau = 20` passes (`s_min = 0.961`, `max_tv = 0.031`), and long $\tau$ fails survival (`0.923, 0.853 < 0.95`).

---

## Theorem 5 — System B: Genuine $C^2$-Smooth 2D Binary Kob–Andersen Glass-Forming Liquid (`KA2D`)

Closing `PCR-3107`'s headline open item (*"It has not been applied to any glass-forming liquid"*), `cpp/bmlj_2d_metabasin.cpp` simulates the 65:35 binary Kob–Andersen Lennard-Jones liquid (`rho = 1.2`, $C^2$-smooth force-and-curvature-shifted cutoff at $r_c = 1.8\sigma_{\alpha\beta} < L/2$, verified `rc_v_err = 7.6e-17`, `rc_f_err = 8.0e-14`, `max_grad_err < 4e-7`, `quench_fails = 0` across **35,000** damped-FIRE quenches, exact sorted `(AA, AB, BB)` pairwise-distance symmetry quotient):
- **Liquid branch & equipartition verified:** After fixing pilot `dt = 0.002` Euler–Maruyama stiffness (`excess = +67.15`) to `dt = 0.0003` (and `dt/2 = 0.00015`), every run satisfies harmonic equipartition $\langle E - U_{\mathrm{IS}}\rangle/N \approx (1 - 1/N)T$ (within `0.005–0.028`), stays amorphous ($\langle|\psi_6|\rangle = 0.193\text{–}0.228$), diffuses freely (`MSD = 32.6–244.0`), and relaxes $F_s(k^*=7.2, t_{\max}) \in [-0.012, +0.009]$.
- **Inherent-structure (IS) vs. metabasin (MB) entropy distinction and emerging spectral hierarchy (unsupervised, no planted labels):** `scripts/analyze_bmlj.py` explicitly separates (a) inherent-structure quantities (`K`, `S_IS`, unbiased IS collision entropy `H_2^U`, and IS gap `S_IS - H_2^U` in `%` of `S_IS`), (b) spectral-gap-selected metabasin groupings (`bestM_grouping`, with `M_used = bestM` maximizing $(1-\lambda_M)/(1-\lambda_{M-1})$ for $M \in [2, 6]$), and (c) fixed four-group metabasin groupings (`M_used = 4`, retained at the top level of each `lag_scan` entry for transparency). All empirical `KA2D` count matrices have small negative eigenvalues (`is_psd = false`), so the corrected general VAMP-2 bound $\sum_{k=1}^M \sigma_{(k)}^2$ of Theorem 1 applies.
  - **Inherent-structure (IS) quantities (NOT metabasin quantities):**
    - `N=16, T=0.80`: `K=53`, `S_IS = 2.364`, `H_2^U(IS) = 1.647`, IS gap `0.716` (`30.3%` of `S_IS`).
    - `N=16, T=0.65`: `K=45`, `S_IS = 1.911`, `H_2^U(IS) = 1.194`, IS gap `0.717` (`37.5%` of `S_IS`).
    - `N=16, T=0.65 (dt/2)`: `K=36`, `S_IS = 1.549`, `H_2^U(IS) = 0.790`, IS gap `0.759` (`49.0%` of `S_IS`).
    - `N=16, T=0.55`: `K=21`, `S_IS = 0.398`, `H_2^U(IS) = 0.133`, IS gap `0.265` (`66.6%` of `S_IS`).
    - `N=16, T=0.45`: `K=24`, `S_IS = 0.924`, `H_2^U(IS) = 0.467`, IS gap `0.457` (`49.4%` of `S_IS`).
    - `N=20, T=0.65`: `K=89`, `S_IS = 3.335`, `H_2^U(IS) = 2.723`, IS gap `0.613` (`18.4%` of `S_IS`).
  - **Spectral-gap-selected (`M_used = bestM`) metabasin quantities (`lag = 1, 4, 16`):**
    - `N=16, T=0.80` (`bestM = 3`, `gapR = 4.85–5.54`): `S_MB = 0.941–0.942`, `H_intra = 1.422–1.424`, `H_2^MB = 0.867–0.868` (MB gap `7.8%`), `pcr_strict = 0`, `pcr_loose = 0`.
    - `N=16, T=0.65` (`bestM = 2`, `gapR = 4.22–7.82`): `S_MB = 0.690`, `H_intra = 1.221`, `H_2^MB = 0.686` (MB gap `0.5%`), `pcr_strict = 0`, `pcr_loose = 0`.
    - `N=16, T=0.65 (dt/2)` (`bestM = 2`, `gapR = 5.76–6.90`): `S_MB = 0.624`, `H_intra = 0.923–0.926`, `H_2^MB = 0.567` (MB gap `9.2%`), `pcr_strict = 0`, `pcr_loose = 0`.
    - `N=16, T=0.55` (`bestM = 2`, `gapR = 13.55–19.41`): `S_MB = 0.160–0.175`, `H_intra = 0.223–0.233`, `H_2^MB = 0.075–0.084` (MB gap `51.8–53.2%`), `pcr_strict = 0`, `pcr_loose = 0`.
    - `N=16, T=0.45` (`bestM = 2`, **`gapR = 39.06–62.08`**): `S_MB = 0.508`, `H_intra = 0.416`, `H_2^MB = 0.395–0.396` (MB gap `22.1–22.2%`), `pcr_strict = 0`, `pcr_loose = 0`.
    - `N=20, T=0.65` (`bestM = 3`, `gapR = 3.29–5.04`, `u = 0.015`, `sizes = [56, 2, 2]`): `S_MB = 0.634–0.636`, `H_intra = 2.612–2.623`, `H_2^MB = 0.418–0.419` (MB gap `34.0–34.1%`), `pcr_loose = 1` (`lag = 1, 4`), Clopper–Pearson `H_2 = [0.40, 0.50]` vs Hoeffding `[0.38, 0.52]`, sharp HT conditional `H_1` upper `0.75` vs `PCR-3107` `0.76` (`lag = 1`).
  - **Fixed four-group (`M_used = 4`) metabasin quantities (`lag = 1, 4, 16`, retained in `lag_scan` top-level fields):**
    - `N=16, T=0.80`: `S_MB = 1.256–1.259`, `H_intra = 1.105–1.108`, `H_2^MB = 1.165–1.169` (MB gap `7.1–7.2%`).
    - `N=16, T=0.65`: `S_MB = 0.958–1.050`, `H_intra = 0.860–0.953`, `H_2^MB = 0.853–0.931` (MB gap `11.0–11.9%`).
    - `N=16, T=0.65 (dt/2)`: `S_MB = 0.810–0.866`, `H_intra = 0.681–0.739`, `H_2^MB = 0.629–0.653` (MB gap `22.4–24.6%`).
    - `N=16, T=0.55`: `S_MB = 0.215–0.220`, `H_intra = 0.177–0.178`, `H_2^MB = 0.083–0.085` (MB gap `61.1–61.3%`).
    - `N=16, T=0.45`: `S_MB = 0.678–0.698`, `H_intra = 0.225–0.246`, `H_2^MB = 0.425–0.432` (MB gap `37.2–38.1%`), `pcr_loose = 1` (`lag = 1`).
    - `N=20, T=0.65` (`u = 0.015`): `S_MB = 1.102–1.138`, `H_intra = 2.110–2.154`, `H_2^MB = 0.903–0.970` (MB gap `14.8–18.1%`), `pcr_loose = 1` (`lag = 1, 4`), Clopper–Pearson `H_2 = [0.91, 1.07]` vs Hoeffding `[0.87, 1.11]`, sharp HT conditional `H_1` upper `1.24` vs `PCR-3107` `1.25` (`lag = 1`).
- **Honest finite-size / ergodicity limitation:** `N=16` single-trajectory runs show glassy sampling variance (`T=0.45` crosses between two competing deep funnels yielding `S_IS = 0.924`, exceeding `T=0.55`'s single-funnel-dominated `0.398`; `T=0.65` at `dt` vs `dt/2` yields `S_IS = 1.911` vs `1.549`). Strict `PCR-3107` (`k=20, eps=0.05, eta=0.10`) passes `0` groups on `KA2D` for both `M = bestM` and `M = 4`, illustrating honestly that strict killed-trajectory certification can return `inconclusive` at these finite trajectories while spectral PCCA+ cleanly exposes the emerging `gapR = 5–62` hierarchy. Bulk thermodynamic-limit metabasin enumeration remains strictly **open**.

---

## Dynamic Primary-Source Audit (`scripts/audit_literature.py`)

`10` `checked_by_calculation` entries (**`6` programmatically flagged**, zero hardcoded booleans) and `15` `manual_reading_only` entries:
- **`AUD-01` (flagged):** `arXiv:2512.20792v1` p. 3 Eq. (6) prints $E_{\mathrm{IS}} - E_0 = -\sigma^2(1+b_v)/(2T)$; exact saddle point of Eqs. (3),(5),(9) is $-\sigma^2(1+b_v)/T$ (ratio `2`).
- **`AUD-02` (flagged):** `arXiv:2512.20792v1` p. 4 Eqs. (10)–(12) omit $1/\sigma_\epsilon$, so the Gamma DOS normalization integral equals $\sigma_\epsilon$ instead of `1`.
- **`AUD-03` (flagged):** `arXiv:2512.20792v1` p. 4 Eq. (14) instructs adopting $W_{-1}$ for $a < 0$ ($\alpha < 1$), where the argument is strictly positive (`+22.046` at $\alpha = 0.5, S_0 = 1.2$) and no real $W_{-1}$ branch exists.
- **`AUD-04` (flagged):** `arXiv:2512.20792v1` Eq. (13)'s Gaussian limit equals $-\sigma^2(1+b_v)/T$, confirming Eq. (6)'s factor-of-2 error.
- **`AUD-05` (flagged):** `PCR-3107` (`#3107`) `proof.md` (`0.95/0.10`) vs `check.py` (`0.90/0.20`) threshold mismatch (matching review report), while reproducing `[50/23, 20/9]`, `H_1 = 0.500402`, `H_2 = 0.385662`.
- **`AUD-09` (flagged):** `arXiv:1902.07679` Eq. (13) Stirling mixing entropy overestimates exact $\ln(N!/(N_A!N_B!))$ by `17.9%` at $N=20$ and `6.9%` at $N=65$ (`0.7%` at $N=1000$).
- Unflagged exact checks: `AUD-06` (`cond-mat/0205283v2` $\alpha(0.435) = 1.967$ vs `2`, `1.7%`), `AUD-07` ($T\Delta t = 1$, error `9.5e-81`), `AUD-08` (`1902.07679` Eq. (19), diff `0`), `AUD-10` (`2611.39626v1` Eqs. (2)–(3), Arb error `8.08e-80`).
