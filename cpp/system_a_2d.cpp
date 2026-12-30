// System A (v2): Smooth 2D periodic 8-well rugged triple-metabasin landscape.
// Each metabasin is a broad Gaussian funnel envelope containing 2-3 strictly distinct
// sub-well local minima (asserted pairwise distance > 0.30).
// Includes Z_3-symmetric equal-weight 6-well control (exact S_conf^MB = ln 3).
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o system_a_2d system_a_2d.cpp -lm

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double TWO_PI = 6.283185307179586476925286766559;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double gauss() {
        double u1 = std::max(1e-15, uniform());
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(TWO_PI * u2);
    }
};

struct Term {
    double cx, cy;
    double amp;   // negative well depth
    double sigx, sigy;
};

struct SeedMin {
    double x, y;
    int mb;
};

struct Landscape {
    std::vector<Term> terms;
    std::vector<SeedMin> seeds;

    explicit Landscape(bool sym) {
        if (sym) {
            // Exact Z_3 symmetry: 3 identical metabasins, 2 distinct sub-wells each (K=6, M=3, exact S_conf^MB = ln 3)
            for (int m = 0; m < 3; ++m) {
                double bx = 1.0 + m * (TWO_PI / 3.0);
                terms.push_back({bx, 3.141592653589793, -2.0, 0.72, 0.85});
                terms.push_back({bx, 3.141592653589793 - 0.42, -2.0, 0.25, 0.24});
                terms.push_back({bx, 3.141592653589793 + 0.42, -2.0, 0.25, 0.24});
                seeds.push_back({bx, 3.141592653589793 - 0.42, m});
                seeds.push_back({bx, 3.141592653589793 + 0.42, m});
            }
        } else {
            // Asymmetric 8-well, 3-metabasin rugged funnel landscape on T^2:
            //   MB 0 (deepest funnel, 3 sub-wells) around (1.40, 1.50)
            //   MB 1 (intermediate funnel, 3 sub-wells) around (4.70, 1.70)
            //   MB 2 (shallowest funnel, 2 sub-wells) around (3.10, 4.70)
            terms = {
                // Broad metabasin envelopes (create inter-MB barrier ~ 3.6 - 4.4 vs intra-MB ~ 1.4 - 1.8)
                {1.40, 1.55, -2.20, 0.85, 0.85},
                {4.70, 1.70, -1.85, 0.85, 0.85},
                {3.10, 4.70, -1.45, 0.75, 0.80},
                // Sub-wells MB 0
                {0.92, 1.25, -2.35, 0.24, 0.23},
                {1.88, 1.32, -2.05, 0.23, 0.25},
                {1.42, 2.08, -1.90, 0.25, 0.23},
                // Sub-wells MB 1
                {4.22, 1.40, -2.15, 0.24, 0.24},
                {5.18, 1.48, -1.90, 0.23, 0.23},
                {4.70, 2.24, -1.75, 0.25, 0.24},
                // Sub-wells MB 2
                {2.68, 4.70, -2.00, 0.24, 0.25},
                {3.52, 4.70, -1.75, 0.23, 0.24},
            };
            seeds = {
                {0.92, 1.25, 0}, {1.88, 1.32, 0}, {1.42, 2.08, 0},
                {4.22, 1.40, 1}, {5.18, 1.48, 1}, {4.70, 2.24, 1},
                {2.68, 4.70, 2}, {3.52, 4.70, 2},
            };
        }
    }

    static double wrap(double x) {
        x = std::fmod(x, TWO_PI);
        if (x < 0.0) x += TWO_PI;
        return x;
    }

    static double torus_dist(double x1, double y1, double x2, double y2) {
        double dx = std::fabs(x1 - x2);
        double dy = std::fabs(y1 - y2);
        dx = std::min(dx, TWO_PI - dx);
        dy = std::min(dy, TWO_PI - dy);
        return std::hypot(dx, dy);
    }

    double eval_and_grad(double x, double y, double &gx, double &gy) const {
        double U = 0.0;
        gx = 0.0;
        gy = 0.0;
        for (const auto &t : terms) {
            double dx = x - t.cx;
            double dy = y - t.cy;
            double sx2 = t.sigx * t.sigx;
            double sy2 = t.sigy * t.sigy;
            double e = t.amp * std::exp(-(1.0 - std::cos(dx)) / sx2 - (1.0 - std::cos(dy)) / sy2);
            U += e;
            gx += e * (-std::sin(dx) / sx2);
            gy += e * (-std::sin(dy) / sy2);
        }
        return U;
    }

    int quench(double x0, double y0, double &mx, double &my,
               const std::vector<std::pair<double, double>> &known_mins) const {
        double x = wrap(x0), y = wrap(y0);
        double gx = 0.0, gy = 0.0;
        double u = eval_and_grad(x, y, gx, gy);
        double step = 0.06;
        for (int it = 0; it < 200; ++it) {
            double gnorm = std::hypot(gx, gy);
            if (gnorm < 1e-7) break;
            double s = std::min(step, 0.20 / gnorm);
            while (s > 1e-12) {
                double nx = wrap(x - s * gx);
                double ny = wrap(y - s * gy);
                double ngx = 0.0, ngy = 0.0;
                double nu = eval_and_grad(nx, ny, ngx, ngy);
                if (nu <= u - 1e-4 * s * gnorm * gnorm) {
                    x = nx; y = ny; gx = ngx; gy = ngy; u = nu;
                    step = std::min(0.18, s * 1.45);
                    break;
                }
                s *= 0.5;
            }
            if (s <= 1e-12) break;
        }
        mx = x; my = y;
        int best_id = -1;
        double best_d = 1e9;
        for (size_t i = 0; i < known_mins.size(); ++i) {
            double d = torus_dist(x, y, known_mins[i].first, known_mins[i].second);
            if (d < best_d) { best_d = d; best_id = static_cast<int>(i); }
        }
        return (best_d < 0.05) ? best_id : -1;
    }
};

}  // namespace

int main(int argc, char **argv) {
    bool sym = false;
    double T = 0.85;
    int n_steps = 800000;
    double dt = 0.004;
    int sample_stride = 10;
    uint64_t seed = 20262255ULL;
    if (argc >= 2) sym = (std::string(argv[1]) == "sym");
    if (argc >= 3) T = std::stod(argv[2]);
    if (argc >= 4) n_steps = std::stoi(argv[3]);
    if (argc >= 5) dt = std::stod(argv[4]);
    if (argc >= 6) sample_stride = std::stoi(argv[5]);
    if (argc >= 7) seed = std::stoull(argv[6]);

    Landscape L(sym);
    std::vector<std::pair<double, double>> mins;
    std::vector<double> min_U;
    std::vector<int> min_mb;
    for (const auto &sd : L.seeds) {
        double mx = 0.0, my = 0.0, gx = 0.0, gy = 0.0;
        L.quench(sd.x, sd.y, mx, my, mins);
        double mu = L.eval_and_grad(mx, my, gx, gy);
        if (std::hypot(gx, gy) > 1e-6) {
            std::cerr << "ERROR: seed did not converge to minimum, |grad|=" << std::hypot(gx, gy) << "\n";
            return 2;
        }
        mins.push_back({mx, my});
        min_U.push_back(mu);
        min_mb.push_back(sd.mb);
    }
    const int K = static_cast<int>(mins.size());
    double min_pair_dist = 1e9;
    for (int i = 0; i < K; ++i)
        for (int j = i + 1; j < K; ++j)
            min_pair_dist = std::min(min_pair_dist, Landscape::torus_dist(mins[i].first, mins[i].second, mins[j].first, mins[j].second));
    if (min_pair_dist < 0.30) {
        std::cerr << "ERROR: minima merged! min_pair_dist=" << min_pair_dist << "\n";
        return 2;
    }

    // Finite-difference gradient check
    double max_grad_err = 0.0;
    {
        const double h = 1e-6;
        for (int i = 0; i < K; ++i) {
            double x = mins[i].first + 0.14, y = mins[i].second - 0.11;
            double gx = 0.0, gy = 0.0, gtmp = 0.0;
            L.eval_and_grad(x, y, gx, gy);
            double fx = (L.eval_and_grad(x + h, y, gtmp, gtmp) - L.eval_and_grad(x - h, y, gtmp, gtmp)) / (2.0 * h);
            double fy = (L.eval_and_grad(x, y + h, gtmp, gtmp) - L.eval_and_grad(x, y - h, gtmp, gtmp)) / (2.0 * h);
            max_grad_err = std::max(max_grad_err, std::max(std::fabs(gx - fx), std::fabs(gy - fy)));
        }
    }

    // Exact 2D periodic midpoint quadrature for Z_i(T) (120x120 grid, fast and accurate)
    const int NG = 120;
    const double dcell = TWO_PI / NG;
    const double beta = 1.0 / T;
    std::vector<double> Z_i(K, 0.0);
    double u_shift = *std::min_element(min_U.begin(), min_U.end());
    for (int ix = 0; ix < NG; ++ix) {
        double x = (ix + 0.5) * dcell;
        for (int iy = 0; iy < NG; ++iy) {
            double y = (iy + 0.5) * dcell;
            double gx = 0.0, gy = 0.0;
            double u = L.eval_and_grad(x, y, gx, gy);
            double wgt = std::exp(-beta * (u - u_shift)) * dcell * dcell;
            if (wgt < 1e-18) continue;
            double mx = 0.0, my = 0.0;
            int id = L.quench(x, y, mx, my, mins);
            if (id >= 0) Z_i[id] += wgt;
        }
    }
    double Z_tot = 0.0;
    for (double z : Z_i) Z_tot += z;
    std::vector<double> pi_exact(K, 0.0);
    for (int i = 0; i < K; ++i) pi_exact[i] = Z_i[i] / Z_tot;

    // Overdamped Langevin MD
    SplitMix64 rng(seed);
    double x = mins[0].first, y = mins[0].second;
    const double noise = std::sqrt(2.0 * T * dt);
    const int burn = 30000;
    for (int st = 0; st < burn; ++st) {
        double gx = 0.0, gy = 0.0;
        L.eval_and_grad(x, y, gx, gy);
        x = Landscape::wrap(x - gx * dt + noise * rng.gauss());
        y = Landscape::wrap(y - gy * dt + noise * rng.gauss());
    }

    std::vector<int> traj;
    traj.reserve(n_steps / sample_stride + 1);
    std::vector<long long> counts(K, 0);
    int unknown = 0;
    for (int st = 0; st < n_steps; ++st) {
        double gx = 0.0, gy = 0.0;
        L.eval_and_grad(x, y, gx, gy);
        x = Landscape::wrap(x - gx * dt + noise * rng.gauss());
        y = Landscape::wrap(y - gy * dt + noise * rng.gauss());
        if (st % sample_stride == 0) {
            double mx = 0.0, my = 0.0;
            int id = L.quench(x, y, mx, my, mins);
            traj.push_back(id);
            if (id >= 0) counts[id]++;
            else unknown++;
        }
    }

    const int lags[] = {1, 2, 4, 8, 16, 32, 64};
    std::cout << std::setprecision(12) << "{\n";
    std::cout << "  \"mode\": \"" << (sym ? "sym" : "asym") << "\",\n";
    std::cout << "  \"T\": " << T << ", \"dt\": " << dt << ", \"sample_stride\": " << sample_stride << ",\n";
    std::cout << "  \"n_samples\": " << traj.size() << ", \"unknown_quenches\": " << unknown << ",\n";
    std::cout << "  \"max_grad_err\": " << max_grad_err << ", \"min_pair_dist\": " << min_pair_dist << ",\n";
    std::cout << "  \"K\": " << K << ",\n";
    std::cout << "  \"min_U\": [";
    for (int i = 0; i < K; ++i) std::cout << (i ? ", " : "") << min_U[i];
    std::cout << "],\n  \"min_mb_truth\": [";
    for (int i = 0; i < K; ++i) std::cout << (i ? ", " : "") << min_mb[i];
    std::cout << "],\n  \"pi_exact\": [";
    for (int i = 0; i < K; ++i) std::cout << (i ? ", " : "") << pi_exact[i];
    std::cout << "],\n  \"md_counts\": [";
    for (int i = 0; i < K; ++i) std::cout << (i ? ", " : "") << counts[i];
    std::cout << "],\n  \"lag_counts\": {\n";
    for (size_t li = 0; li < sizeof(lags) / sizeof(lags[0]); ++li) {
        int lag = lags[li];
        std::vector<std::vector<long long>> C(K, std::vector<long long>(K, 0));
        for (size_t t = 0; t + lag < traj.size(); ++t) {
            int a = traj[t], b = traj[t + lag];
            if (a >= 0 && b >= 0) C[a][b]++;
        }
        std::cout << "    \"" << lag << "\": [";
        for (int i = 0; i < K; ++i) {
            std::cout << (i ? ", [" : "[");
            for (int j = 0; j < K; ++j) std::cout << (j ? "," : "") << C[i][j];
            std::cout << "]";
        }
        std::cout << "]" << (li + 1 < sizeof(lags) / sizeof(lags[0]) ? "," : "") << "\n";
    }
    std::cout << "  }\n}\n";
    return 0;
}
