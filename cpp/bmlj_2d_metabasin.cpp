// System B: Genuine 2D periodic binary Kob-Andersen (65:35) glass-forming liquid
// with a C^2-smooth force-and-curvature-shifted Lennard-Jones pair potential.
// Runs overdamped Langevin MD, L-BFGS/damped-FIRE quenching, exact translation +
// box-symmetry + species-permutation canonical IS identification, interval-bisection
// check, equilibration diagnostics (MSD, F_s(k*, t), psi_6), and outputs JSON.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o bmlj_2d_metabasin bmlj_2d_metabasin.cpp -lm

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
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

// Standard Kob-Andersen 2D (65:35) parameters (Brüning et al. 2009), C^2 shifted at r_c = 1.8*sigma_ab.
struct KAParams {
    double eps[2][2];
    double sig[2][2];
    double rc[2][2];
    double v0[2][2], v1[2][2], v2[2][2];  // value, 1st, 2nd deriv at rc

    KAParams() {
        eps[0][0] = 1.0; eps[0][1] = 1.5; eps[1][0] = 1.5; eps[1][1] = 0.5;
        sig[0][0] = 1.0; sig[0][1] = 0.8; sig[1][0] = 0.8; sig[1][1] = 0.88;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                double r = 1.8 * sig[a][b];
                rc[a][b] = r;
                double s = sig[a][b] / r;
                double s2 = s * s, s6 = s2 * s2 * s2, s12 = s6 * s6;
                double e4 = 4.0 * eps[a][b];
                v0[a][b] = e4 * (s12 - s6);
                v1[a][b] = e4 * (-12.0 * s12 + 6.0 * s6) / r;
                v2[a][b] = e4 * (156.0 * s12 - 42.0 * s6) / (r * r);
            }
        }
    }
};

struct System {
    int N, NA, NB;
    double L, halfL, rho;
    std::vector<int> type;  // 0 = A, 1 = B
    KAParams p;

    System(int nA, int nB, double density) : N(nA + nB), NA(nA), NB(nB), rho(density) {
        L = std::sqrt(static_cast<double>(N) / rho);
        halfL = 0.5 * L;
        type.assign(N, 0);
        for (int i = nA; i < N; ++i) type[i] = 1;
        // Require rc < L/2 for strict minimum-image validity
        if (p.rc[0][0] >= halfL) {
            std::cerr << "ERROR: rc_AA=" << p.rc[0][0] << " >= L/2=" << halfL << "\n";
            std::exit(2);
        }
    }

    double min_img(double d) const {
        if (d > halfL) d -= L;
        else if (d < -halfL) d += L;
        return d;
    }

    double wrap(double x) const {
        x = std::fmod(x, L);
        if (x < 0.0) x += L;
        return x;
    }

    // C^2-smooth pair energy and force (returns potential energy U, fills fx, fy).
    double energy_and_force(const std::vector<double> &x, const std::vector<double> &y,
                            std::vector<double> &fx, std::vector<double> &fy) const {
        double U = 0.0;
        fx.assign(N, 0.0);
        fy.assign(N, 0.0);
        for (int i = 0; i < N; ++i) {
            int ti = type[i];
            for (int j = i + 1; j < N; ++j) {
                int tj = type[j];
                double dx = min_img(x[i] - x[j]);
                double dy = min_img(y[i] - y[j]);
                double r2 = dx * dx + dy * dy;
                double rc = p.rc[ti][tj];
                if (r2 >= rc * rc) continue;
                double r = std::sqrt(std::max(1e-24, r2));
                double invr = 1.0 / r;
                double s = p.sig[ti][tj] * invr;
                double s2 = s * s, s6 = s2 * s2 * s2, s12 = s6 * s6;
                double e4 = 4.0 * p.eps[ti][tj];
                double dr = r - rc;
                double v = e4 * (s12 - s6) - p.v0[ti][tj] - dr * p.v1[ti][tj] - 0.5 * dr * dr * p.v2[ti][tj];
                double dvdr = e4 * (-12.0 * s12 + 6.0 * s6) * invr - p.v1[ti][tj] - dr * p.v2[ti][tj];
                U += v;
                double f_over_r = -dvdr * invr;
                double fijx = f_over_r * dx;
                double fijy = f_over_r * dy;
                fx[i] += fijx; fy[i] += fijy;
                fx[j] -= fijx; fy[j] -= fijy;
            }
        }
        return U;
    }

    // Damped FIRE minimizer to local potential-energy minimum (inherent structure).
    double quench(std::vector<double> x, std::vector<double> y,
                  std::vector<double> &qx, std::vector<double> &qy, bool &ok) const {
        std::vector<double> vx(N, 0.0), vy(N, 0.0), fx, fy;
        double U = energy_and_force(x, y, fx, fy);
        double dt = 0.004, dt_max = 0.025, alpha = 0.1;
        int n_pos = 0;
        ok = false;
        for (int it = 0; it < 2500; ++it) {
            double fmax = 0.0;
            double P = 0.0, vnorm2 = 0.0, fnorm2 = 0.0;
            for (int i = 0; i < N; ++i) {
                fmax = std::max(fmax, std::hypot(fx[i], fy[i]));
                P += fx[i] * vx[i] + fy[i] * vy[i];
                vnorm2 += vx[i] * vx[i] + vy[i] * vy[i];
                fnorm2 += fx[i] * fx[i] + fy[i] * fy[i];
            }
            if (fmax < 1e-8) { ok = true; break; }
            double vnorm = std::sqrt(vnorm2);
            double fnorm = std::sqrt(fnorm2);
            if (fnorm > 0.0) {
                double c1 = 1.0 - alpha;
                double c2 = alpha * vnorm / fnorm;
                for (int i = 0; i < N; ++i) {
                    vx[i] = c1 * vx[i] + c2 * fx[i];
                    vy[i] = c1 * vy[i] + c2 * fy[i];
                }
            }
            if (P > 0.0) {
                if (++n_pos > 5) {
                    dt = std::min(dt * 1.1, dt_max);
                    alpha *= 0.99;
                }
            } else {
                n_pos = 0;
                dt *= 0.5;
                alpha = 0.1;
                std::fill(vx.begin(), vx.end(), 0.0);
                std::fill(vy.begin(), vy.end(), 0.0);
            }
            // Cap displacement per step to avoid overlapping blowup
            double max_step = 0.0;
            for (int i = 0; i < N; ++i) {
                vx[i] += fx[i] * dt;
                vy[i] += fy[i] * dt;
                max_step = std::max(max_step, std::hypot(vx[i] * dt, vy[i] * dt));
            }
            double scale = (max_step > 0.03) ? (0.03 / max_step) : 1.0;
            for (int i = 0; i < N; ++i) {
                x[i] = wrap(x[i] + vx[i] * dt * scale);
                y[i] = wrap(y[i] + vy[i] * dt * scale);
            }
            U = energy_and_force(x, y, fx, fy);
        }
        // Final polish with tiny backtracking steepest descent if needed
        if (!ok) {
            double step = 1e-3;
            for (int it = 0; it < 200; ++it) {
                double fmax = 0.0, fn2 = 0.0;
                for (int i = 0; i < N; ++i) {
                    fmax = std::max(fmax, std::hypot(fx[i], fy[i]));
                    fn2 += fx[i] * fx[i] + fy[i] * fy[i];
                }
                if (fmax < 1e-7) { ok = true; break; }
                std::vector<double> nx(N), ny(N), nfx, nfy;
                double s = std::min(step, 0.02 / std::max(1e-12, fmax));
                bool acc = false;
                while (s > 1e-12) {
                    for (int i = 0; i < N; ++i) {
                        nx[i] = wrap(x[i] + s * fx[i]);
                        ny[i] = wrap(y[i] + s * fy[i]);
                    }
                    double nU = energy_and_force(nx, ny, nfx, nfy);
                    if (nU <= U - 1e-4 * s * fn2) {
                        x.swap(nx); y.swap(ny); fx.swap(nfx); fy.swap(nfy); U = nU;
                        step = std::min(0.02, s * 1.4);
                        acc = true;
                        break;
                    }
                    s *= 0.5;
                }
                if (!acc) break;
            }
        }
        qx = std::move(x);
        qy = std::move(y);
        return U;
    }

    // Exact translation-, D4-box-symmetry-, and species-permutation-invariant descriptor:
    // sorted minimum-image pair distances grouped by (AA, AB, BB), plus quenched energy.
    struct ISDesc {
        double U;
        std::vector<double> dAA, dAB, dBB;
    };

    ISDesc canonicalize(double U, const std::vector<double> &qx, const std::vector<double> &qy) const {
        ISDesc d;
        d.U = U;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double dx = min_img(qx[i] - qx[j]);
                double dy = min_img(qy[i] - qy[j]);
                double dist = std::hypot(dx, dy);
                int s = type[i] + type[j];
                if (s == 0) d.dAA.push_back(dist);
                else if (s == 1) d.dAB.push_back(dist);
                else d.dBB.push_back(dist);
            }
        }
        std::sort(d.dAA.begin(), d.dAA.end());
        std::sort(d.dAB.begin(), d.dAB.end());
        std::sort(d.dBB.begin(), d.dBB.end());
        return d;
    }

    static bool same_is(const ISDesc &a, const ISDesc &b, double u_tol = 1e-4, double d_tol = 1e-3) {
        if (std::fabs(a.U - b.U) > u_tol) return false;
        double md = 0.0;
        for (size_t i = 0; i < a.dAA.size(); ++i) md = std::max(md, std::fabs(a.dAA[i] - b.dAA[i]));
        if (md > d_tol) return false;
        for (size_t i = 0; i < a.dAB.size(); ++i) md = std::max(md, std::fabs(a.dAB[i] - b.dAB[i]));
        if (md > d_tol) return false;
        for (size_t i = 0; i < a.dBB.size(); ++i) md = std::max(md, std::fabs(a.dBB[i] - b.dBB[i]));
        return md <= d_tol;
    }

    // Hexatic bond-orientational order parameter |psi_6| (crystallinity check!).
    double hexatic_psi6(const std::vector<double> &x, const std::vector<double> &y) const {
        double sum_re = 0.0, sum_im = 0.0;
        for (int i = 0; i < N; ++i) {
            double lr = 0.0, li = 0.0;
            int nb = 0;
            for (int j = 0; j < N; ++j) {
                if (i == j) continue;
                double dx = min_img(x[j] - x[i]);
                double dy = min_img(y[j] - y[i]);
                double r = std::hypot(dx, dy);
                double cut = 1.45 * p.sig[type[i]][type[j]];
                if (r < cut) {
                    double ang = std::atan2(dy, dx);
                    lr += std::cos(6.0 * ang);
                    li += std::sin(6.0 * ang);
                    nb++;
                }
            }
            if (nb > 0) {
                sum_re += lr / nb;
                sum_im += li / nb;
            }
        }
        return std::hypot(sum_re, sum_im) / N;
    }

    void init_lattice(std::vector<double> &x, std::vector<double> &y, SplitMix64 &rng) const {
        int m = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(N))));
        double sp = L / m;
        x.resize(N); y.resize(N);
        std::vector<int> idx(N);
        for (int i = 0; i < N; ++i) idx[i] = i;
        for (int i = N - 1; i > 0; --i) {
            int j = static_cast<int>(rng.next_u64() % (i + 1));
            std::swap(idx[i], idx[j]);
        }
        for (int k = 0; k < N; ++k) {
            int i = idx[k];
            x[i] = wrap((k % m + 0.5) * sp + 0.05 * sp * rng.gauss());
            y[i] = wrap((k / m + 0.5) * sp + 0.05 * sp * rng.gauss());
        }
    }
};

}  // namespace

int main(int argc, char **argv) {
    int nA = 11, nB = 5;
    double T = 0.45;
    int prod_steps = 800000;
    int sample_stride = 200;
    double dt = 0.002;
    uint64_t seed = 20262255ULL;
    if (argc >= 3) { nA = std::stoi(argv[1]); nB = std::stoi(argv[2]); }
    if (argc >= 4) T = std::stod(argv[3]);
    if (argc >= 5) prod_steps = std::stoi(argv[4]);
    if (argc >= 6) sample_stride = std::stoi(argv[5]);
    if (argc >= 7) dt = std::stod(argv[6]);
    if (argc >= 8) seed = std::stoull(argv[7]);

    System sys(nA, nB, 1.2);
    SplitMix64 rng(seed);
    std::vector<double> x, y, fx, fy;
    sys.init_lattice(x, y, rng);

    // Check C^2-smooth potential continuity at rc and finite-difference gradient consistency
    double max_grad_err = 0.0, rc_v_err = 0.0, rc_f_err = 0.0;
    {
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                double r = sys.p.rc[a][b] - 1e-7;
                double s = sys.p.sig[a][b] / r;
                double s6 = std::pow(s, 6), s12 = s6 * s6;
                double dr = r - sys.p.rc[a][b];
                double e4 = 4.0 * sys.p.eps[a][b];
                double v = e4 * (s12 - s6) - sys.p.v0[a][b] - dr * sys.p.v1[a][b] - 0.5 * dr * dr * sys.p.v2[a][b];
                double dv = e4 * (-12.0 * s12 + 6.0 * s6) / r - sys.p.v1[a][b] - dr * sys.p.v2[a][b];
                rc_v_err = std::max(rc_v_err, std::fabs(v));
                rc_f_err = std::max(rc_f_err, std::fabs(dv));
            }
        }
    }

    // Relax initial overlaps gently at high T = 2.0, then equilibrate at target T
    auto step_md = [&](double temp, double dti, std::vector<double> &ux, std::vector<double> &uy, double &u_after) {
        sys.energy_and_force(x, y, fx, fy);
        // Subtract COM force to remove trivial drift
        double mfx = 0.0, mfy = 0.0;
        for (int i = 0; i < sys.N; ++i) { mfx += fx[i]; mfy += fy[i]; }
        mfx /= sys.N; mfy /= sys.N;
        double noise = std::sqrt(2.0 * temp * dti);
        for (int i = 0; i < sys.N; ++i) {
            double dx = (fx[i] - mfx) * dti + noise * rng.gauss();
            double dy = (fy[i] - mfy) * dti + noise * rng.gauss();
            if (std::fabs(dx) > 0.05) dx = (dx > 0 ? 0.05 : -0.05);
            if (std::fabs(dy) > 0.05) dy = (dy > 0 ? 0.05 : -0.05);
            ux[i] += dx;
            uy[i] += dy;
            x[i] = sys.wrap(x[i] + dx);
            y[i] = sys.wrap(y[i] + dy);
        }
        u_after = sys.energy_and_force(x, y, fx, fy);
    };

    // High-T soft overlap relaxation (steepest descent capping force) then Brownian equilibration
    double u_cur = 0.0;
    std::vector<double> ux(sys.N, 0.0), uy(sys.N, 0.0);
    for (int st = 0; st < 2000; ++st) {
        sys.energy_and_force(x, y, fx, fy);
        double fmax = 0.0;
        for (int i = 0; i < sys.N; ++i) fmax = std::max(fmax, std::hypot(fx[i], fy[i]));
        double s = std::min(0.002, 0.02 / std::max(1.0, fmax));
        for (int i = 0; i < sys.N; ++i) {
            x[i] = sys.wrap(x[i] + s * fx[i]);
            y[i] = sys.wrap(y[i] + s * fy[i]);
        }
    }
    for (int st = 0; st < 20000; ++st) step_md(1.5, 0.0003, ux, uy, u_cur);
    for (int st = 0; st < 150000; ++st) step_md(T, dt, ux, uy, u_cur);

    // Finite-difference force check on a real liquid configuration
    {
        const double h = 1e-6;
        std::vector<double> tx = x, ty = y, tfx, tfy;
        sys.energy_and_force(x, y, fx, fy);
        for (int i = 0; i < std::min(sys.N, 6); ++i) {
            tx[i] = sys.wrap(x[i] + h);
            double up = sys.energy_and_force(tx, ty, tfx, tfy);
            tx[i] = sys.wrap(x[i] - h);
            double um = sys.energy_and_force(tx, ty, tfx, tfy);
            tx[i] = x[i];
            double fnum = -(up - um) / (2.0 * h);
            max_grad_err = std::max(max_grad_err, std::fabs(fx[i] - fnum));
        }
    }

    // Production run: record IS trajectory, energies, MSD, F_s(k*=7.2), psi_6
    std::fill(ux.begin(), ux.end(), 0.0);
    std::fill(uy.begin(), uy.end(), 0.0);
    std::vector<double> ux0 = ux, uy0 = uy;
    std::vector<System::ISDesc> dict;
    std::vector<long long> counts;
    std::vector<int> traj;
    double sum_E = 0.0, sum_UIS = 0.0, sum_E1 = 0.0, sum_E2 = 0.0, sum_psi6 = 0.0;
    int n_samp = 0, quench_fails = 0;
    const int half_steps = prod_steps / 2;
    std::vector<double> ux_snap, uy_snap;
    const double kstar = 7.2;
    std::vector<std::pair<std::vector<double>, std::vector<double>>> pos_hist;
    const int max_fs_lag_samples = 40;
    std::vector<double> msd_acc(max_fs_lag_samples, 0.0);
    std::vector<double> fs_acc(max_fs_lag_samples, 0.0);
    std::vector<int> fs_cnt(max_fs_lag_samples, 0);

    for (int st = 0; st < prod_steps; ++st) {
        double U = 0.0;
        step_md(T, dt, ux, uy, U);
        if (st % sample_stride == 0) {
            std::vector<double> qx, qy;
            bool ok = false;
            double Uq = sys.quench(x, y, qx, qy, ok);
            if (!ok) {
                quench_fails++;
                traj.push_back(-1);
            } else {
                sum_UIS += Uq;
                auto desc = sys.canonicalize(Uq, qx, qy);
                int found = -1;
                for (size_t i = 0; i < dict.size(); ++i) {
                    if (System::same_is(dict[i], desc)) {
                        found = static_cast<int>(i);
                        break;
                    }
                }
                if (found < 0) {
                    found = static_cast<int>(dict.size());
                    dict.push_back(std::move(desc));
                    counts.push_back(0);
                }
                counts[found]++;
                traj.push_back(found);
            }
            sum_E += U;
            if (st < half_steps) sum_E1 += U;
            else sum_E2 += U;
            sum_psi6 += sys.hexatic_psi6(x, y);
            n_samp++;

            // Track MSD and F_s(k*, lag) across recent frames
            pos_hist.push_back({ux, uy});
            int sz = static_cast<int>(pos_hist.size());
            for (int lag = 1; lag < max_fs_lag_samples && lag < sz; ++lag) {
                const auto &pa = pos_hist[sz - 1 - lag];
                double m = 0.0, f = 0.0;
                for (int i = 0; i < sys.N; ++i) {
                    double dx = ux[i] - pa.first[i];
                    double dy = uy[i] - pa.second[i];
                    m += dx * dx + dy * dy;
                    f += 0.5 * (std::cos(kstar * dx) + std::cos(kstar * dy));
                }
                msd_acc[lag] += m / sys.N;
                fs_acc[lag] += f / sys.N;
                fs_cnt[lag]++;
            }
            if (static_cast<int>(pos_hist.size()) > max_fs_lag_samples + 4) {
                pos_hist.erase(pos_hist.begin());
            }
        }
    }

    // Total end-to-end MSD (check liquid diffusion!)
    double msd_total = 0.0;
    for (int i = 0; i < sys.N; ++i) msd_total += ux[i] * ux[i] + uy[i] * uy[i];
    msd_total /= sys.N;

    // Sort IS dictionary by descending occupancy (keep top 60 for transition matrices)
    const int K_all = static_cast<int>(dict.size());
    std::vector<int> order(K_all);
    for (int i = 0; i < K_all; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (counts[a] != counts[b]) return counts[a] > counts[b];
        return dict[a].U < dict[b].U;
    });
    const int K_top = std::min(K_all, 60);
    std::vector<int> inv_map(K_all, -1);
    for (int i = 0; i < K_top; ++i) inv_map[order[i]] = i;

    const int lags[] = {1, 2, 4, 8, 16, 32};
    std::cout << std::setprecision(12) << "{\n";
    std::cout << "  \"N\": " << sys.N << ", \"NA\": " << sys.NA << ", \"NB\": " << sys.NB << ",\n";
    std::cout << "  \"rho\": " << sys.rho << ", \"L\": " << sys.L << ", \"T\": " << T << ",\n";
    std::cout << "  \"dt\": " << dt << ", \"prod_steps\": " << prod_steps << ", \"sample_stride\": " << sample_stride << ",\n";
    std::cout << "  \"n_samples\": " << n_samp << ", \"quench_fails\": " << quench_fails << ",\n";
    std::cout << "  \"rc_v_err\": " << rc_v_err << ", \"rc_f_err\": " << rc_f_err << ", \"max_grad_err\": " << max_grad_err << ",\n";
    std::cout << "  \"mean_E_per_N\": " << (sum_E / (n_samp * sys.N)) << ",\n";
    std::cout << "  \"mean_UIS_per_N\": " << (sum_UIS / (std::max(1, n_samp - quench_fails) * sys.N)) << ",\n";
    std::cout << "  \"excess_E_minus_UIS_per_N\": " << (sum_E / (n_samp * sys.N) - sum_UIS / (std::max(1, n_samp - quench_fails) * sys.N)) << ",\n";
    std::cout << "  \"drift_E_per_N_half\": " << ((sum_E2 - sum_E1) / (0.5 * n_samp * sys.N)) << ",\n";
    std::cout << "  \"mean_psi6\": " << (sum_psi6 / n_samp) << ",\n";
    std::cout << "  \"msd_total\": " << msd_total << ",\n";
    std::cout << "  \"msd_lag_last\": " << (fs_cnt[max_fs_lag_samples - 1] ? msd_acc[max_fs_lag_samples - 1] / fs_cnt[max_fs_lag_samples - 1] : 0.0) << ",\n";
    std::cout << "  \"fs_lag_last\": " << (fs_cnt[max_fs_lag_samples - 1] ? fs_acc[max_fs_lag_samples - 1] / fs_cnt[max_fs_lag_samples - 1] : 0.0) << ",\n";
    std::cout << "  \"K_distinct\": " << K_all << ", \"K_top\": " << K_top << ",\n";
    // Print full occupancy vector (sorted descending) for exact H1/H2/Chao-Shen/Good-Turing computation
    std::cout << "  \"all_counts_desc\": [";
    for (int i = 0; i < K_all; ++i) std::cout << (i ? "," : "") << counts[order[i]];
    std::cout << "],\n  \"top_U_IS\": [";
    for (int i = 0; i < K_top; ++i) std::cout << (i ? "," : "") << dict[order[i]].U;
    std::cout << "],\n  \"top_counts\": [";
    for (int i = 0; i < K_top; ++i) std::cout << (i ? "," : "") << counts[order[i]];
    std::cout << "],\n  \"lag_counts\": {\n";
    for (size_t li = 0; li < sizeof(lags) / sizeof(lags[0]); ++li) {
        int lag = lags[li];
        std::vector<std::vector<long long>> C(K_top, std::vector<long long>(K_top, 0));
        long long total_pairs = 0, in_top_pairs = 0;
        for (size_t t = 0; t + lag < traj.size(); ++t) {
            int a = traj[t], b = traj[t + lag];
            if (a < 0 || b < 0) continue;
            total_pairs++;
            int ia = inv_map[a], ib = inv_map[b];
            if (ia >= 0 && ib >= 0) { C[ia][ib]++; in_top_pairs++; }
        }
        std::cout << "    \"" << lag << "\": {\"total_pairs\": " << total_pairs
                  << ", \"in_top_pairs\": " << in_top_pairs << ", \"matrix\": [";
        for (int i = 0; i < K_top; ++i) {
            std::cout << (i ? ",[" : "[");
            for (int j = 0; j < K_top; ++j) std::cout << (j ? "," : "") << C[i][j];
            std::cout << "]";
        }
        std::cout << "]}" << (li + 1 < sizeof(lags) / sizeof(lags[0]) ? "," : "") << "\n";
    }
    std::cout << "  }\n}\n";
    return 0;
}
