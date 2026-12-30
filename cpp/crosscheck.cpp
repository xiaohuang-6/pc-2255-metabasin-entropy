// Zero-dependency ISO C++17 cross-check of PC-2255 Theorems 1, 2, 3.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o crosscheck crosscheck.cpp -lm

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

double h_atom(double x) { return (x <= 0.0) ? 0.0 : -x * std::log(x); }

// Halley solver for real branches of Lambert W(z) (branch 0 for z >= -1/e, -1 for -1/e <= z < 0).
double lambertw_real(double z, int branch) {
    const double e_inv = std::exp(-1.0);
    if (branch == 0) {
        if (z < -e_inv - 1e-15) return std::numeric_limits<double>::quiet_NaN();
        double w = (z < 1.0) ? std::max(-0.99, z) : std::log(z) - std::log(std::log(z) + 1.0);
        if (z < -0.3) w = -1.0 + std::sqrt(2.0 * (std::exp(1.0) * z + 1.0));
        for (int it = 0; it < 64; ++it) {
            double ew = std::exp(w);
            double f = w * ew - z;
            double fp = ew * (w + 1.0);
            double denom = fp - (w + 2.0) * f / (2.0 * w + 2.0);
            double dw = f / denom;
            w -= dw;
            if (std::fabs(dw) <= 1e-15 * (1.0 + std::fabs(w))) break;
        }
        return w;
    } else {
        if (z >= 0.0 || z < -e_inv - 1e-15) return std::numeric_limits<double>::quiet_NaN();
        double L1 = std::log(-z);
        double L2 = std::log(-L1);
        double w = L1 - L2 + L2 / L1;
        for (int it = 0; it < 64; ++it) {
            double ew = std::exp(w);
            double f = w * ew - z;
            double fp = ew * (w + 1.0);
            double denom = fp - (w + 2.0) * f / (2.0 * w + 2.0);
            double dw = f / denom;
            w -= dw;
            if (std::fabs(dw) <= 1e-15 * (1.0 + std::fabs(w))) break;
        }
        return w;
    }
}

// Sharp Harremoes-Topsoe two-point bounds for fixed c_tilde = sum q_i^2 and cardinality M.
std::pair<double, double> sharp_ht_bounds(double c_tilde, int M) {
    c_tilde = std::max(1.0 / M, std::min(1.0, c_tilde));
    double hmin = std::numeric_limits<double>::infinity();
    double hmax = -1.0;
    for (int s = 2; s <= M; ++s) {
        for (int m1 = 1; m1 <= s / 2; ++m1) {
            int m2 = s - m1;
            double disc = static_cast<double>(m1) * m2 * (s * c_tilde - 1.0);
            if (disc < -1e-14) continue;
            disc = std::max(0.0, disc);
            double rt = std::sqrt(disc);
            for (int sgn : {-1, 1}) {
                double x = (m1 + sgn * rt) / (static_cast<double>(m1) * s);
                double y = (1.0 - m1 * x) / m2;
                if (x >= -1e-14 && y >= -1e-14) {
                    x = std::max(0.0, std::min(1.0 / m1, x));
                    y = std::max(0.0, (1.0 - m1 * x) / m2);
                    double H = m1 * h_atom(x) + m2 * h_atom(y);
                    hmin = std::min(hmin, H);
                    hmax = std::max(hmax, H);
                }
            }
        }
    }
    return {hmin, hmax};
}

}  // namespace

int main() {
    std::cout << std::setprecision(17);

    // T1: Chain rule identity on witness z = {1.7, 0.9, 0.6, 0.3}, s = {2.1, 2.4, 1.8, 3.0}
    const double z[4] = {1.7, 0.9, 0.6, 0.3};
    const double sv[4] = {2.1, 2.4, 1.8, 3.0};
    double Zt = z[0] + z[1] + z[2] + z[3];
    double pi[4];
    for (int i = 0; i < 4; ++i) pi[i] = z[i] / Zt;
    double Z1 = z[0] + z[1], Z2 = z[2] + z[3];
    double p1 = Z1 / Zt, p2 = Z2 / Zt;
    double Sc_IS = 0.0, Sv_tot = 0.0;
    for (int i = 0; i < 4; ++i) { Sc_IS += h_atom(pi[i]); Sv_tot += pi[i] * sv[i]; }
    double Sc_MB = h_atom(p1) + h_atom(p2);
    double S_in1 = h_atom(z[0] / Z1) + h_atom(z[1] / Z1);
    double S_in2 = h_atom(z[2] / Z2) + h_atom(z[3] / Z2);
    double Sv1 = (z[0] * sv[0] + z[1] * sv[1]) / Z1;
    double Sv2 = (z[2] * sv[2] + z[3] * sv[3]) / Z2;
    double t1_err = std::fabs((Sc_IS + Sv_tot) - (Sc_MB + p1 * (S_in1 + Sv1) + p2 * (S_in2 + Sv2)));

    // T1: Exact 3-state CK defect at r=0.25, e0=0.04, e1=0.002
    const double r = 0.25, e0 = 0.04, e1 = 0.002;
    const double P[3][3] = {
        {1.0 - r - e0, r, e0},
        {r, 1.0 - r - e1, e1},
        {e0, e1, 1.0 - e0 - e1}
    };
    double P2[3][3] = {};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) P2[i][j] += P[i][k] * P[k][j];
    double Pb1_G2 = 0.5 * (P[0][2] + P[1][2]);
    double Pb2_G2 = 0.5 * (P2[0][2] + P2[1][2]);
    double Pb1sq_G2 = (1.0 - Pb1_G2) * Pb1_G2 + Pb1_G2 * P[2][2];
    double d2_G2 = Pb2_G2 - Pb1sq_G2;
    double d2_exact = -0.25 * (e0 - e1) * (e0 - e1);
    double t1_ck_err = std::fabs(d2_G2 - d2_exact);

    // T2: Sharp Harremoes-Topsoe at M=20, c_tilde=0.25 and u=0.10
    auto ht20 = sharp_ht_bounds(0.25, 20);
    double u = 0.10;
    double ht_res_lo = u * (std::log(1.0 / u) + ht20.first);
    double ht_res_hi = u * (std::log(1.0 / u) + ht20.second);

    // T2: Exact U-stat variance formula at unequal pi={0.4,0.3,0.2,0.1}, N=60
    const double pu[4] = {0.4, 0.3, 0.2, 0.1};
    double Cu = 0.0, T3u = 0.0;
    for (double x : pu) { Cu += x * x; T3u += x * x * x; }
    const double Ns = 60.0;
    double var_U = (4.0 * (Ns - 2.0) / (Ns * (Ns - 1.0))) * (T3u - Cu * Cu)
                 + (2.0 / (Ns * (Ns - 1.0))) * (Cu - Cu * Cu);

    // T3: Gamma PEL Lambert-W branches at S0=1.2, alpha=2.5 and alpha=0.5
    double S0 = 1.2, agt = 2.5, alt = 0.5;
    double arg_gt = -(1.0 / (agt - 1.0)) * std::exp(-S0 / (agt - 1.0));
    double x_w0 = -(agt - 1.0) * lambertw_real(arg_gt, 0);
    double x_wm1 = -(agt - 1.0) * lambertw_real(arg_gt, -1);
    double arg_lt = -(1.0 / (alt - 1.0)) * std::exp(-S0 / (alt - 1.0));
    double x_lt_w0 = -(alt - 1.0) * lambertw_real(arg_lt, 0);

    // T3: Gamma vs Gaussian gap at s0=1.0, sig0^2=0.5, a0=4.0, T=0.75
    double s0 = 1.0, sig0_sq = 0.5, a0 = 4.0, T = 0.75;
    double sp_ = std::sqrt(sig0_sq / a0);
    double bt = 1.0 / T;
    double uu = bt * sp_;
    double g_gap = 0.5 * bt * bt * sig0_sq;
    double gam_s1 = s0 + a0 * (uu / (1.0 + uu) - std::log(1.0 + uu));
    double gam_s2 = s0 + a0 * std::log((1.0 + 2.0 * uu) / ((1.0 + uu) * (1.0 + uu)));
    double gam_gap = gam_s1 - gam_s2;

    std::cout << "{\n";
    std::cout << "  \"t1_chain_err\": " << t1_err << ",\n";
    std::cout << "  \"t1_Sc_IS\": " << Sc_IS << ",\n";
    std::cout << "  \"t1_Sc_MB\": " << Sc_MB << ",\n";
    std::cout << "  \"t1_ck_d2_G2\": " << d2_G2 << ",\n";
    std::cout << "  \"t1_ck_err\": " << t1_ck_err << ",\n";
    std::cout << "  \"t2_ht20_c025_lo\": " << ht20.first << ",\n";
    std::cout << "  \"t2_ht20_c025_hi\": " << ht20.second << ",\n";
    std::cout << "  \"t2_ht_res_lo\": " << ht_res_lo << ",\n";
    std::cout << "  \"t2_ht_res_hi\": " << ht_res_hi << ",\n";
    std::cout << "  \"t2_ustat_var_unequal_N60\": " << var_U << ",\n";
    std::cout << "  \"t3_gamma_gt1_W0\": " << x_w0 << ",\n";
    std::cout << "  \"t3_gamma_gt1_Wm1\": " << x_wm1 << ",\n";
    std::cout << "  \"t3_gamma_lt1_W0\": " << x_lt_w0 << ",\n";
    std::cout << "  \"t3_gauss_gap_T075\": " << g_gap << ",\n";
    std::cout << "  \"t3_gamma_a4_gap_T075\": " << gam_gap << "\n";
    std::cout << "}\n";
    return 0;
}
