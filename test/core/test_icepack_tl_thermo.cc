// The column physics TL of the vertical thermodynamics (icepack_tl_thermo.F90) on single
// categories, against Icepack's thermo_vertical:
//   the mirror's state after thermo_vertical equals Icepack's (to 1e-10 of each group);
//   TL = central finite difference of Icepack's thermo_vertical, with the Picard solver
//   converged tightly (dTemp_errmax 1e-11 K), per group of variables
//   (v, vs, Tsf, qice, sice, qsno) to 1e-6 of the response;
//   the Jacobian from TL columns equals the one from AD rows (1e-12), and
//   <L dx, y> = <dx, L' y> to 1e-11 of sum |y_i L_ij dx_j|.
// Cases: cold snow-covered ice; cold bare thin ice in sunlight (sw_redist); melting snow (thin,
// thick, in strong sun); melting bare ice with basal melt; snowfall and condensation; flooding (snow ice);
// sublimation; thin ice growing fast (rapid drainage).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "column/IcepackColumns.h"
#include "IceConfig.h"

extern "C" {
void icb_thermo_test_init();
int icb_thermo_reclen();
int icb_thermo_nstate();
void icb_thermo_pack(const double * x, const double * f, const double * Sswabs,
                     const double * Iswabs, double * r);
int icb_thermo_nl(const double * r, double dt, double * x);
void icb_thermo_mirror(const double * r, double dt, double * x);
void icb_thermo_tl(const double * r, double dt, int adjoint, double * dx);
void icb_thermo_set_tolerances(double dtemp, double ferr);
void icb_thermo_set_hold_density(int flag);
}

namespace {
using namespace icemodel;

int failures = 0;
void report(bool ok, const std::string & what) {
  std::printf("%-7s %s\n", ok ? "ok" : "FAILED", what.c_str());
  if (!ok) ++failures;
}

const double dt = 300.0;
int nilyr = 7, nslyr = 1, nstate = 0;

unsigned long seed = 4321;
double uniform() {   // in [-1, 1)
  seed = seed * 6364136223846793005UL + 1442695040888963407UL;
  return static_cast<double>((seed >> 11) & ((1UL << 53) - 1)) / static_cast<double>(1UL << 52) - 1.0;
}

struct Case {
  std::string name;
  double a, h, hs, Tsf, Ttop, Stop, Sbot;
  // forcing: flw, potT (K), Qa, fsnow, fbot, sst, fswsfc, fswint (spread over the ice layers)
  double flw, potT, Qa, fsnow, fbot, sst, fswsfc, fswint;
  double Sswabs = 0.0;
  double eps = 1.0e-3;   // finite difference step, in units of the perturbation
};

// groups of the state: a, v, vs, Tsf, qice, sice, qsno
struct Group {
  const char * name;
  int b, e;
};
std::vector<Group> groups() {
  return {{"a", 0, 1},
          {"v", 1, 2},
          {"vs", 2, 3},
          {"Tsf", 3, 4},
          {"qice", 4, 4 + nilyr},
          {"sice", 4 + nilyr, 4 + 2 * nilyr},
          {"qsno", 4 + 2 * nilyr, nstate}};
}

std::vector<double> record(const Case & c) {
  const double Tbot = -1.85, sss = 34.0;
  std::vector<double> x(nstate);
  x[0] = c.a;
  x[1] = c.a * c.h;
  x[2] = c.a * c.hs;
  x[3] = c.Tsf;
  for (int k = 0; k < nilyr; ++k) {
    const double z = (k + 0.5) / nilyr;
    const double T = c.Ttop + (Tbot - c.Ttop) * z;
    const double S = c.Stop + (c.Sbot - c.Stop) * z;
    x[4 + nilyr + k] = S;
    x[4 + k] = IcepackColumns::mushyEnthalpy(T, S);
  }
  const double Ts = std::min(c.Tsf, 0.0) * 0.5 + c.Ttop * 0.5;
  for (int k = 0; k < nslyr; ++k) x[4 + 2 * nilyr + k] = -330.0 * (-2106.0 * Ts + 3.34e5);
  const double rhoa = 1.3, U = 5.0, Cd = 1.3e-3;
  // apond, hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef, fswsfc, fswint
  const std::vector<double> f = {0.0,  0.0,  c.flw, c.potT, c.Qa, rhoa, c.fsnow, c.fbot, Tbot,
                                 sss,  c.sst, rhoa * 2.835e6 * Cd * U, rhoa * 1005.0 * Cd * U,
                                 c.fswsfc, c.fswint + c.Sswabs};  // fswint: snow and ice
  std::vector<double> Ssw(nslyr, c.Sswabs / nslyr), Isw(nilyr);
  double w = 0.0;
  for (int k = 0; k < nilyr; ++k) w += std::exp(-1.5 * k);
  for (int k = 0; k < nilyr; ++k) Isw[k] = c.fswint * std::exp(-1.5 * k) / w;
  std::vector<double> r(icb_thermo_reclen());
  icb_thermo_pack(x.data(), f.data(), Ssw.data(), Isw.data(), r.data());
  return r;
}

// a perturbation of the state's scale, at fixed area (the thermodynamics does not change it)
std::vector<double> perturbation(const std::vector<double> & r, bool everywhere) {
  std::vector<double> d(nstate, 0.0);
  if (everywhere) {
    for (auto & x : d) x = uniform();
    return d;
  }
  d[0] = 0.01 * r[0] * uniform();
  d[1] = 0.02 * r[1] * uniform();
  d[2] = 0.02 * r[2] * uniform();
  d[3] = 0.3 * uniform();
  for (int k = 0; k < nilyr; ++k) {
    d[4 + k] = 1.0e6 * uniform();
    d[4 + nilyr + k] = 0.2 * uniform();
  }
  for (int k = 0; k < nslyr; ++k) d[4 + 2 * nilyr + k] = 1.0e6 * uniform();
  return d;
}

std::vector<double> nonlinear(std::vector<double> r, const std::vector<double> & x, bool & ok) {
  std::copy(x.begin(), x.end(), r.begin());
  std::vector<double> y(nstate);
  ok = icb_thermo_nl(r.data(), dt, y.data()) == 0;
  return y;
}

double groupError(const std::vector<double> & ref, const std::vector<double> & y, const Group & g,
                  double & scale) {
  double num = 0, den = 0;
  for (int i = g.b; i < g.e; ++i) {
    num += (y[i] - ref[i]) * (y[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  scale = std::sqrt(den);
  return std::sqrt(num / std::max(den, 1.0e-300));
}

}  // namespace

int main(int argc, char ** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_icepack_tl_thermo <ice_in>\n");
    return 2;
  }
  IceConfig config;
  config.namelist = Namelist(argv[1]);
  config.dims.ncat = 5;
  config.dims.nilyr = nilyr;
  config.dims.nslyr = nslyr;
  IcepackColumns::initParameters(config);
  icb_thermo_test_init();
  nstate = icb_thermo_nstate();

  if (const char * fn = std::getenv("THERMO_RECORDS")) {
    // diagnostics: records from a model run (ICEMODEL_TL_DUMP): the mirror against Icepack, and
    // the scaled Jacobian of the TL and of Icepack's finite difference, largest entries
    std::ifstream in(fn);
    std::string line;
    const int reclen = icb_thermo_reclen();
    std::vector<double> sc(nstate);
    sc[0] = 0.01; sc[1] = 0.01; sc[2] = 0.003; sc[3] = 0.5;
    for (int k = 0; k < nilyr; ++k) { sc[4 + k] = 1.0e6; sc[4 + nilyr + k] = 0.5; }
    for (int k = 0; k < nslyr; ++k) sc[4 + 2 * nilyr + k] = 3.0e5;
    const char * nm[] = {"a", "v", "vs", "Tsf"};
    auto name = [&](int i) {
      if (i < 4) return std::string(nm[i]);
      if (i < 4 + nilyr) return "q" + std::to_string(i - 3);
      if (i < 4 + 2 * nilyr) return "S" + std::to_string(i - 3 - nilyr);
      return "qs" + std::to_string(i - 3 - 2 * nilyr);
    };
    int nrec = 0;
    while (std::getline(in, line) && nrec < 60) {
      std::istringstream ss(line);
      double g, n0;
      int kk, sub, col;
      ss >> g >> kk >> sub >> col >> n0;
      std::vector<double> r(reclen);
      for (auto & v : r) ss >> v;
      if (!ss) continue;
      static std::vector<double> last;
      if (r == last) continue;
      last = r;
      ++nrec;
      const std::vector<double> x(r.begin(), r.begin() + nstate);
      std::printf("record %d (step %d substep %d col %d |in| %.2e), gain %.1f: a %.4e h %.4e hs %.4e Tsf %.4f\n", nrec, kk, sub, col, n0, g, x[0],
                  x[1] / x[0], x[2] / x[0], x[3]);
      icb_thermo_set_tolerances(5.0e-4, 1.0e-3);
      bool ok;
      const auto ynl = nonlinear(r, x, ok);
      std::vector<double> ym(nstate);
      icb_thermo_mirror(r.data(), dt, ym.data());
      std::printf("  Icepack ran %d; out: h %.4e hs %.4e Tsf %.4f (mirror Tsf %.4f)\n", ok,
                  ynl[1] / ynl[0], ynl[2] / ynl[0], ynl[3], ym[3]);
      {
        // the held Jacobian (cat_apply below the hold area), scaled: largest entries and its
        // spectral radius (power iteration)
        std::vector<double> J(nstate * nstate);
        icb_thermo_set_hold_density(1);
        for (int j = 0; j < nstate; ++j) {
          std::vector<double> e(nstate, 0.0);
          e[j] = 1;
          icb_thermo_tl(r.data(), dt, 0, e.data());
          for (int i = 0; i < nstate; ++i) J[i * nstate + j] = e[i];
        }
        icb_thermo_set_hold_density(0);
        const double h = x[1] / x[0], hs = x[2] / x[0];
        for (int i = 3; i < nstate; ++i) {
          J[i * nstate + 0] += h * J[i * nstate + 1] + hs * J[i * nstate + 2];
          J[i * nstate + 1] = 0;
          J[i * nstate + 2] = 0;
        }
        std::vector<double> Js(nstate * nstate);
        for (int i = 0; i < nstate; ++i)
          for (int j = 0; j < nstate; ++j) Js[i * nstate + j] = J[i * nstate + j] * sc[j] / sc[i];
        std::vector<double> z(nstate, 1.0), z2(nstate);
        double rho = 0;
        for (int it = 0; it < 500; ++it) {
          double nn = 0;
          for (int i = 0; i < nstate; ++i) {
            z2[i] = 0;
            for (int j = 0; j < nstate; ++j) z2[i] += Js[i * nstate + j] * z[j];
            nn += z2[i] * z2[i];
          }
          nn = std::sqrt(nn);
          rho = nn;
          for (int i = 0; i < nstate; ++i) z[i] = z2[i] / nn;
        }
        std::printf("  TL a,v,vs block (scaled):");
        for (int i = 0; i < 3; ++i) std::printf(" [%.4f %.4f %.4f]", Js[i * nstate], Js[i * nstate + 1], Js[i * nstate + 2]);
        std::printf("\n");
        {
          std::printf("  z and held J z (scaled):");
          for (int i = 0; i < nstate; ++i) {
            double w = 0;
            for (int j = 0; j < nstate; ++j) w += Js[i * nstate + j] * z[j];
            if (std::abs(z[i]) > 1e-3 || std::abs(w) > 1e-3) std::printf(" %s %.3f>%.3f", name(i).c_str(), z[i], w);
          }
          std::printf("\n  z(a,v,vs) %.3e %.3e %.3e; held column a:", z[0], z[1], z[2]);
          for (int i = 0; i < nstate; ++i) if (std::abs(Js[i * nstate]) > 1) std::printf(" %s %.3e", name(i).c_str(), Js[i * nstate]);
          std::printf("; row a:");
          for (int j = 0; j < nstate; ++j) if (std::abs(Js[j]) > 1e-6) std::printf(" %s %.3e", name(j).c_str(), Js[j]);
          std::printf("\n");
        }
        std::printf("  held Jacobian (scaled): spectral radius ~ %.3f; eigvec:", rho);
        for (int i = 0; i < nstate; ++i) if (std::abs(z[i]) > 0.1) std::printf(" %s %.2f", name(i).c_str(), z[i]);
        std::printf("\n");
        {
          // Icepack along the eigenvector: its growth factor (projection on the eigenvector)
          icb_thermo_set_tolerances(1.0e-11, 1.0e-3);
          bool ok0;
          const auto y0 = nonlinear(r, x, ok0);
          {
            std::vector<double> e(nstate);
            for (int i = 0; i < nstate; ++i) e[i] = z[i] * sc[i];
            icb_thermo_tl(r.data(), dt, 0, e.data());
            double pr = 0, nz = 0;
            for (int i = 0; i < nstate; ++i) { pr += e[i] / sc[i] * z[i]; nz += z[i] * z[i]; }
            std::printf("    TL along it: projection %.4f (|z|^2 %.3f); TL out:", pr, nz);
            for (int i = 0; i < nstate; ++i) if (std::abs(e[i] / sc[i]) > 0.05) std::printf(" %s %.3f", name(i).c_str(), e[i] / sc[i]);
            std::printf("\n");
          }
          for (const double eps : {1.0, 1e-2, 1e-4}) {
            std::vector<double> rp = r;
            for (int i = 0; i < nstate; ++i) rp[i] += eps * z[i] * sc[i];
            const std::vector<double> xp(rp.begin(), rp.begin() + nstate);
            bool okp;
            const auto yp = nonlinear(rp, xp, okp);
            std::printf("    Icepack out, step %.0e:", eps);
            for (int i = 0; i < nstate; ++i) if (std::abs((yp[i] - y0[i]) / sc[i] / eps) > 0.05) std::printf(" %s %.3f", name(i).c_str(), (yp[i] - y0[i]) / sc[i] / eps);
            std::printf("\n");
          }
          for (const double eps : {1.0, 1e-2, 1e-4, -1e-4, -1e-2, -1.0}) {
            std::vector<double> rp = r;
            for (int i = 3; i < nstate; ++i) rp[i] += eps * z[i] * sc[i];
            const std::vector<double> xp(rp.begin(), rp.begin() + nstate);
            bool okp;
            const auto yp = nonlinear(rp, xp, okp);
            double pr = 0;
            for (int i = 0; i < nstate; ++i) pr += (yp[i] - y0[i]) / sc[i] * z[i];
            std::printf("    Icepack along it at fixed a, v, vs, step %.0e: growth %.4f (ran %d %d)\n", eps, pr / eps, ok0, okp);
          }
        }
        for (int i = 0; i < nstate; ++i)
          for (int j = 0; j < nstate; ++j)
            if (std::abs(Js[i * nstate + j]) > 1.0 && i != j)
              std::printf("    held d%s/d%s scaled %.3e\n", name(i).c_str(), name(j).c_str(),
                          Js[i * nstate + j]);
        for (int i = 0; i < nstate; ++i)
          if (std::abs(Js[i * nstate + i]) > 1.0)
            std::printf("    held d%s/d%s (diagonal) %.4f\n", name(i).c_str(), name(i).c_str(),
                        Js[i * nstate + i]);
      }
      if (std::getenv("THERMO_NO_FD")) continue;
      icb_thermo_set_tolerances(1.0e-11, 1.0e-3);
      for (int j = 0; j < nstate; ++j) {
        std::vector<double> e(nstate, 0.0);
        e[j] = sc[j];
        std::vector<double> tl = e;
        icb_thermo_tl(r.data(), dt, 0, tl.data());
        const double epss[4] = {1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
        std::vector<std::vector<double>> fds;
        bool allok = true;
        for (const double eps : epss) {
          std::vector<double> xp = x, xm = x;
          xp[j] += eps * sc[j];
          xm[j] -= eps * sc[j];
          bool o1, o2;
          const auto p1 = nonlinear(r, xp, o1), m1 = nonlinear(r, xm, o2);
          allok = allok && o1 && o2;
          std::vector<double> f(nstate);
          for (int i = 0; i < nstate; ++i) f[i] = (p1[i] - m1[i]) / (2 * eps) / sc[i];
          fds.push_back(f);
        }
        int shown = 0;
        for (int i = 0; i < nstate; ++i) {
          const double t = tl[i] / sc[i];
          if (std::abs(t) > 3 || std::abs(fds[1][i]) > 3) {
            if (++shown > 4) break;
            std::printf("    d%-4s/d%-4s scaled: TL %10.3e FD(1e-2..1e-5) %10.3e %10.3e %10.3e %10.3e%s\n",
                        name(i).c_str(), name(j).c_str(), t, fds[0][i], fds[1][i], fds[2][i],
                        fds[3][i], allok ? "" : " (a run aborted)");
          }
        }
      }
    }
    return 0;
  }

  //       name                       a    h    hs    Tsf    Ttop  Stop Sbot  flw   potT    Qa      fsnow  fbot  sst    fswsfc fswint
  std::vector<Case> cases = {
      {"cold, snow",                 0.9, 1.5, 0.20, -18.0, -12.0, 3.0, 6.0, 180., 255.15, 4.0e-4, 0.0,    2.0, -1.8,  0.0,  0.0},
      {"cold bare thin ice, sun",    0.6, 0.3, 0.0,  -8.0,  -6.0,  6.0, 9.0, 220., 263.15, 1.5e-3, 0.0,    2.0, -1.8,  60.0, 8.0},
      {"melting snow",               0.8, 1.2, 0.10, -0.5,  -1.5,  2.0, 4.0, 290., 273.65, 3.8e-3, 0.0,    5.0, -1.5,  30.0, 0.0, 1.0},
      {"melting thick snow",         0.8, 1.2, 0.30, -0.2,  -1.0,  2.0, 4.0, 300., 274.15, 4.0e-3, 0.0,    5.0, -1.5,  40.0, 0.0, 2.0},
      {"melting snow, strong sun",   0.8, 1.2, 0.10, -0.1,  -0.5,  2.0, 4.0, 315., 275.15, 4.5e-3, 0.0,    5.0, -1.5,  100.0, 0.0, 5.0},
      {"melting bare ice, basal",    0.7, 1.0, 0.0,  -0.2,  -1.0,  2.0, 4.0, 315., 274.65, 4.5e-3, 0.0,    40.0, 0.5,  150.0, 20.0},
      {"snowfall, condensation",     0.9, 0.8, 0.05, -15.0, -9.0,  4.0, 7.0, 200., 268.15, 2.6e-3, 3.0e-5, 2.0, -1.8,  0.0,  0.0},
      {"flooding",                   0.9, 0.25, 0.22, -10.0, -6.0, 6.0, 9.0, 200., 263.15, 1.2e-3, 0.0,    2.0, -1.8,  0.0,  0.0},
      {"sublimation",                0.9, 2.0, 0.30, -20.0, -15.0, 2.0, 5.0, 170., 253.15, 1.0e-5, 0.0,    1.0, -1.8,  0.0,  0.0},
      {"thin ice growing",           0.5, 0.12, 0.0, -14.0, -8.0, 10.0, 14.0, 170., 250.15, 3.0e-4, 0.0,  1.0, -1.8,  0.0,  0.0},
  };
  const auto gs = groups();
  for (const auto & c : cases) {
    const std::vector<double> r = record(c);
    const std::vector<double> x(r.begin(), r.begin() + nstate);
    // the mirror against Icepack, at Icepack's tolerances
    icb_thermo_set_tolerances(5.0e-4, 1.0e-3);
    bool ok;
    const std::vector<double> ynl = nonlinear(r, x, ok);
    report(ok, c.name + ": Icepack's thermo_vertical ran");
    std::vector<double> ym(nstate);
    icb_thermo_mirror(r.data(), dt, ym.data());
    double worst = 0, scale;
    for (const auto & g : gs) {
      if (g.e == g.b) continue;
      worst = std::max(worst, groupError(ynl, ym, g, scale) * (scale > 0 ? 1 : 0));
    }
    char buf[300];
    std::snprintf(buf, sizeof(buf), "%s: mirror = Icepack, %.2e (h %.4f -> %.4f, hs %.4f -> %.4f)",
                  c.name.c_str(), worst, x[1] / x[0], ynl[1] / std::max(ynl[0], 1e-300),
                  x[2] / x[0], ynl[2] / std::max(ynl[0], 1e-300));
    report(worst < 1.0e-10, buf);
    if (std::getenv("THERMO_DEBUG")) {
      for (int i = 0; i < nstate; ++i)
        std::printf("  %2d x %14.6e  icepack %14.6e  mirror %14.6e\n", i, x[i], ynl[i], ym[i]);
    }

    // TL against central differences, tight Picard
    icb_thermo_set_tolerances(1.0e-11, 1.0e-3);
    const std::vector<double> d = perturbation(r, false);
    std::vector<double> xp = x, xm = x;
    for (int i = 0; i < nstate; ++i) {
      xp[i] += c.eps * d[i];
      xm[i] -= c.eps * d[i];
    }
    bool okp, okm;
    const std::vector<double> yp = nonlinear(r, xp, okp), ym2 = nonlinear(r, xm, okm);
    std::vector<double> fd(nstate), tl = d;
    for (int i = 0; i < nstate; ++i) fd[i] = (yp[i] - ym2[i]) / (2 * c.eps);
    icb_thermo_tl(r.data(), dt, 0, tl.data());
    report(okp && okm, c.name + ": perturbed runs");
    if (std::getenv("THERMO_DEBUG")) {
      std::vector<double> rp = r, rm = r, mp(nstate), mm(nstate);
      std::copy(xp.begin(), xp.end(), rp.begin());
      std::copy(xm.begin(), xm.end(), rm.begin());
      icb_thermo_mirror(rp.data(), dt, mp.data());
      icb_thermo_mirror(rm.data(), dt, mm.data());
      for (int i = 0; i < nstate; ++i)
        std::printf("  %2d d %14.6e  FD %14.6e  TL %14.6e  mirror FD %14.6e\n", i, d[i], fd[i],
                    tl[i], (mp[i] - mm[i]) / (2 * c.eps));
    }
    for (const auto & g : gs) {
      if (g.e == g.b) continue;
      const double e = groupError(fd, tl, g, scale);
      if (scale == 0) {
        double s = 0;
        for (int i = g.b; i < g.e; ++i) s += tl[i] * tl[i];
        std::snprintf(buf, sizeof(buf), "%s: %s no response (TL %.2e)", c.name.c_str(), g.name,
                      std::sqrt(s));
        report(s < 1e-20, buf);
        continue;
      }
      std::snprintf(buf, sizeof(buf), "%s: %s TL - FD %.2e (|FD| %.3e)", c.name.c_str(), g.name,
                    e, scale);
      report(e < 1.0e-6, buf);
    }

    if (std::getenv("THERMO_DEBUG")) {
      // per input group: the largest relative TL - FD error over the outputs
      for (const auto & gi : gs) {
        if (gi.e == gi.b) continue;
        std::vector<double> dg(nstate, 0.0);
        for (int i = gi.b; i < gi.e; ++i) dg[i] = d[i];
        std::vector<double> xp2 = x, xm2 = x, tl2 = dg;
        for (int i = 0; i < nstate; ++i) {
          xp2[i] += c.eps * dg[i];
          xm2[i] -= c.eps * dg[i];
        }
        bool o1, o2;
        const auto p2 = nonlinear(r, xp2, o1), m2 = nonlinear(r, xm2, o2);
        icb_thermo_tl(r.data(), dt, 0, tl2.data());
        std::printf("  input %-5s:", gi.name);
        for (const auto & go : gs) {
          if (go.e == go.b) continue;
          std::vector<double> f2(nstate);
          for (int i = 0; i < nstate; ++i) f2[i] = (p2[i] - m2[i]) / (2 * c.eps);
          double sc;
          const double e = groupError(f2, tl2, go, sc);
          std::printf(" %s %.1e/%.1e", go.name, e, sc);
        }
        std::printf("\n");
      }
    }
    // adjoint: the Jacobian from TL columns and from AD rows, and the dot-product test relative
    // to sum |y_i J_ij dx_j| (the terms' scales differ by 1e8, v against qice)
    std::vector<double> JT(nstate * nstate), JA(nstate * nstate);
    for (int j = 0; j < nstate; ++j) {
      std::vector<double> e(nstate, 0.0), e2(nstate, 0.0);
      e[j] = 1;
      e2[j] = 1;
      icb_thermo_tl(r.data(), dt, 0, e.data());
      icb_thermo_tl(r.data(), dt, 1, e2.data());
      for (int i = 0; i < nstate; ++i) {
        JT[i * nstate + j] = e[i];
        JA[j * nstate + i] = e2[i];
      }
    }
    double jerr = 0;
    for (int k = 0; k < nstate * nstate; ++k) {
      const double m = std::max(std::abs(JT[k]), std::abs(JA[k]));
      if (m > 0) jerr = std::max(jerr, std::abs(JT[k] - JA[k]) / m);
    }
    std::snprintf(buf, sizeof(buf), "%s: TL and AD Jacobians, largest relative difference %.2e",
                  c.name.c_str(), jerr);
    report(jerr < 1.0e-12, buf);
    const std::vector<double> dx = perturbation(r, true), y = perturbation(r, true);
    std::vector<double> ldx = dx, lty = y;
    icb_thermo_tl(r.data(), dt, 0, ldx.data());
    icb_thermo_tl(r.data(), dt, 1, lty.data());
    double lhs = 0, rhs = 0, mag = 0;
    for (int i = 0; i < nstate; ++i) {
      lhs += ldx[i] * y[i];
      rhs += dx[i] * lty[i];
      for (int j = 0; j < nstate; ++j) mag += std::abs(y[i] * JT[i * nstate + j] * dx[j]);
    }
    const double rel = std::abs(lhs - rhs) / std::max(mag, 1.0e-300);
    std::snprintf(buf, sizeof(buf), "%s: adjoint test %.2e", c.name.c_str(), rel);
    // 1e-11: the TL's chain cancels (enthalpies of 3e8 J m-3 against their differences), so
    // L dx and the sum of L's columns times dx differ by up to 5e-11 of an element
    report(rel < 1.0e-11, buf);
  }
  icb_thermo_set_tolerances(5.0e-4, 1.0e-3);
  std::printf(failures ? "FAILED\n" : "OK\n");
  return failures ? 1 : 0;
}
