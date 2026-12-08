// The TL of linear_itd (icepack_tl_itd.F90) on single columns, against Icepack's linear_itd:
//   the mirror's state after linear_itd equals Icepack's (to 1e-12 of each variable);
//   the exact TL (icb_tl_set_exact(1)) = central finite difference of Icepack's linear_itd,
//   per variable (a, v, vs, Tsfc, qice, sice, qsno) to 1e-6 of the response, for increments of
//   the state and of aicen_init, vicen_init;
//   <L dx, y> = <dx, L' y> to 1e-12 of sum |terms|, exact and default;
//   the default equals the exact TL for an increment of the tracers alone.
// Cases: growth (ice moves up); melt (thin ice melts out of category 1, ice moves down); growth
// of category 1 and melt above; growth into an empty category; melt below hi_min; growth too
// fast to remap (identity).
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
int icb_query_int(const char * name);
void icb_tl_set_exact(int flag);
int icb_itd_reclen();
void icb_itd_pack(const double * ai, const double * vi, const double * a, const double * v,
                  const double * vs, const double * trc, double Tf, double * r);
void icb_itd_apply(const double * r, int adjoint, double * da, double * dv, double * dvs,
                   double * dtrc, double * dai, double * dvi);
void icb_itd_mirror(const double * r, double * a, double * v, double * vs, double * trc);
int icb_itd_nl_column(const double * ai, const double * vi, double * a, double * v, double * vs,
                      double * trc, double Tf);
}

namespace {
using namespace icemodel;

int failures = 0;
void report(bool ok, const std::string & what) {
  std::printf("%-7s %s\n", ok ? "ok" : "FAILED", what.c_str());
  if (!ok) ++failures;
}

int ncat, nilyr, nslyr, ntrcr, ntTsfc, ntQ, ntS, ntQs;
double Tf = -1.8;

// a column: the state and aicen_init, vicen_init
struct Column {
  std::vector<double> a, v, vs, trc, ai, vi;
};

struct Case {
  std::string name;
  std::vector<double> a, h, dh;   // area, thickness before the thermodynamics, its change
  bool remaps = true;
};

unsigned long seed = 4242;
double uniform() {   // in [-1, 1)
  seed = seed * 6364136223846793005UL + 1442695040888963407UL;
  return static_cast<double>((seed >> 11) & ((1UL << 53) - 1)) / static_cast<double>(1UL << 52) - 1.0;
}

Column state(const Case & c) {
  Column x;
  x.a = c.a;
  x.ai = c.a;
  x.v.resize(ncat);
  x.vi.resize(ncat);
  x.vs.resize(ncat);
  x.trc.assign(static_cast<size_t>(ntrcr) * ncat, 0.0);
  for (int n = 0; n < ncat; ++n) {
    x.vi[n] = c.a[n] * c.h[n];
    x.v[n] = c.a[n] * (c.h[n] + c.dh[n]);
    x.vs[n] = c.a[n] * (0.05 + 0.03 * n);
    double * t = &x.trc[static_cast<size_t>(n) * ntrcr];
    t[ntTsfc - 1] = c.a[n] > 0 ? -12.0 + 1.5 * n : Tf;
    for (int k = 0; k < nilyr; ++k) {
      const double T = -12.0 + 10.0 * (k + 0.5) / nilyr + 0.4 * n;
      const double S = 3.0 + 4.0 * (k + 0.5) / nilyr + 0.2 * n;
      t[ntS - 1 + k] = c.a[n] > 0 ? S : 0.0;
      t[ntQ - 1 + k] = c.a[n] > 0 ? IcepackColumns::mushyEnthalpy(T, S) : 0.0;
    }
    for (int k = 0; k < nslyr; ++k) t[ntQs - 1 + k] = c.a[n] > 0 ? -1.15e8 - 2.0e6 * n : 0.0;
  }
  return x;
}

bool tlTracer(int l) {   // l: 0-based tracer index
  if (l == ntTsfc - 1) return true;
  if (l >= ntQ - 1 && l < ntQ - 1 + nilyr) return true;
  if (l >= ntS - 1 && l < ntS - 1 + nilyr) return true;
  return l >= ntQs - 1 && l < ntQs - 1 + nslyr;
}

// small (relative to the state) or random (adjoint tests); none on empty categories when small
Column perturbation(const Column & x, bool random) {
  Column d;
  d.a.assign(ncat, 0.0);
  d.v.assign(ncat, 0.0);
  d.vs.assign(ncat, 0.0);
  d.ai.assign(ncat, 0.0);
  d.vi.assign(ncat, 0.0);
  d.trc.assign(x.trc.size(), 0.0);
  for (int n = 0; n < ncat; ++n) {
    if (!random && x.a[n] <= 0) continue;
    const double s = random ? 1.0 : 0.01;
    d.a[n] = s * (random ? 1.0 : x.a[n]) * uniform();
    d.v[n] = s * (random ? 1.0 : x.v[n]) * uniform();
    d.vs[n] = s * (random ? 1.0 : x.vs[n]) * uniform();
    d.ai[n] = s * (random ? 1.0 : x.ai[n]) * uniform();
    d.vi[n] = s * (random ? 1.0 : x.vi[n]) * uniform();
    double * t = &d.trc[static_cast<size_t>(n) * ntrcr];
    const double * xt = &x.trc[static_cast<size_t>(n) * ntrcr];
    for (int l = 0; l < ntrcr; ++l) {
      if (tlTracer(l)) t[l] = random ? uniform() : 0.01 * std::abs(xt[l]) * uniform();
    }
  }
  return d;
}

Column axpy(double s, const Column & d, const Column & x) {
  Column y = x;
  for (int n = 0; n < ncat; ++n) {
    y.a[n] += s * d.a[n];
    y.v[n] += s * d.v[n];
    y.vs[n] += s * d.vs[n];
    y.ai[n] += s * d.ai[n];
    y.vi[n] += s * d.vi[n];
  }
  for (size_t l = 0; l < y.trc.size(); ++l) y.trc[l] += s * d.trc[l];
  return y;
}

std::vector<double> record(const Column & x) {
  std::vector<double> r(icb_itd_reclen());
  icb_itd_pack(x.ai.data(), x.vi.data(), x.a.data(), x.v.data(), x.vs.data(), x.trc.data(), Tf,
               r.data());
  return r;
}

Column nonlinear(Column x, bool & ok) {
  ok = icb_itd_nl_column(x.ai.data(), x.vi.data(), x.a.data(), x.v.data(), x.vs.data(),
                         x.trc.data(), Tf) == 0;
  return x;
}

Column mirror(const Column & x) {
  Column y = x;
  icb_itd_mirror(record(x).data(), y.a.data(), y.v.data(), y.vs.data(), y.trc.data());
  return y;
}

// TL: the output's ai, vi are zero; adjoint: the state's adjoint and those of ai, vi
Column linear(const Column & x, Column d, bool adjoint) {
  const auto r = record(x);
  icb_itd_apply(r.data(), adjoint ? 1 : 0, d.a.data(), d.v.data(), d.vs.data(), d.trc.data(),
                d.ai.data(), d.vi.data());
  if (!adjoint) {
    std::fill(d.ai.begin(), d.ai.end(), 0.0);
    std::fill(d.vi.begin(), d.vi.end(), 0.0);
  }
  return d;
}

double dot(const Column & x, const Column & y, bool withInit, double * mag = nullptr) {
  double s = 0.0, m = 0.0;
  auto add = [&](double p) { s += p; m += std::abs(p); };
  for (int n = 0; n < ncat; ++n) {
    add(x.a[n] * y.a[n]);
    add(x.v[n] * y.v[n]);
    add(x.vs[n] * y.vs[n]);
    if (withInit) {
      add(x.ai[n] * y.ai[n]);
      add(x.vi[n] * y.vi[n]);
    }
  }
  for (size_t l = 0; l < x.trc.size(); ++l) {
    if (tlTracer(static_cast<int>(l % ntrcr))) add(x.trc[l] * y.trc[l]);
  }
  if (mag) *mag = m;
  return s;
}

struct Group {
  std::string name;
  std::vector<double> f, t;
};

std::vector<Group> groups(const Column & f, const Column & t) {
  std::vector<Group> g = {{"aicen"}, {"vicen"}, {"vsnon"}, {"Tsfc"}, {"qice"}, {"sice"}, {"qsno"}};
  for (int n = 0; n < ncat; ++n) {
    g[0].f.push_back(f.a[n]); g[0].t.push_back(t.a[n]);
    g[1].f.push_back(f.v[n]); g[1].t.push_back(t.v[n]);
    g[2].f.push_back(f.vs[n]); g[2].t.push_back(t.vs[n]);
    const size_t o = static_cast<size_t>(n) * ntrcr;
    g[3].f.push_back(f.trc[o + ntTsfc - 1]); g[3].t.push_back(t.trc[o + ntTsfc - 1]);
    for (int k = 0; k < nilyr; ++k) {
      g[4].f.push_back(f.trc[o + ntQ - 1 + k]); g[4].t.push_back(t.trc[o + ntQ - 1 + k]);
      g[5].f.push_back(f.trc[o + ntS - 1 + k]); g[5].t.push_back(t.trc[o + ntS - 1 + k]);
    }
    for (int k = 0; k < nslyr; ++k) {
      g[6].f.push_back(f.trc[o + ntQs - 1 + k]); g[6].t.push_back(t.trc[o + ntQs - 1 + k]);
    }
  }
  return g;
}

void compare(const std::string & what, const Column & f, const Column & t, double tol) {
  for (const auto & gr : groups(f, t)) {
    double scale = 0.0, err = 0.0;
    for (size_t l = 0; l < gr.f.size(); ++l) {
      scale = std::max(scale, std::abs(gr.f[l]));
      err = std::max(err, std::abs(gr.f[l] - gr.t[l]));
    }
    const double rel = scale > 0 ? err / scale : err;
    char buf[240];
    std::snprintf(buf, sizeof(buf), "%s, %s (largest %.3e, error %.2e)", what.c_str(),
                  gr.name.c_str(), scale, rel);
    report(rel < tol, buf);
  }
}

bool changed(const Column & x, const Column & y) {
  double s = 0.0;
  for (int n = 0; n < ncat; ++n) s += std::abs(x.a[n] - y.a[n]) + std::abs(x.v[n] - y.v[n]);
  return s > 0.0;
}
}  // namespace

int main(int argc, char ** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_icepack_tl_itd <ice_in>\n");
    return 2;
  }
  IceConfig config;
  config.namelist = Namelist(argv[1]);
  config.dims.ncat = 5;
  config.dims.nilyr = 7;
  config.dims.nslyr = 1;
  IcepackColumns::initParameters(config);
  ncat = config.dims.ncat;
  nilyr = config.dims.nilyr;
  nslyr = config.dims.nslyr;
  ntrcr = icb_query_int("ntrcr");
  ntTsfc = icb_query_int("nt_Tsfc");
  ntQ = icb_query_int("nt_qice");
  ntS = icb_query_int("nt_sice");
  ntQs = icb_query_int("nt_qsno");

  // replay of records dumped by the column physics TL (ICEMODEL_TL_DUMP): the record's state,
  // the largest entries of the default Jacobian (scaled) and, for its largest column, Icepack's
  // finite difference at increment-size and small steps
  if (const char * fn = std::getenv("ITD_RECORDS")) {
    const int ns = 4 + 2 * nilyr + nslyr;
    const double sa = 0.01, sv = 0.01, svs = 0.003, sT = 0.5, sq = 1e6, sS = 0.5, sqs = 3e5;
    auto vscale = [&](int j) {   // j: index in the block layout
      if (j >= ncat * ns) return j < ncat * ns + ncat ? sa : sv;
      const int l = j % ns;
      if (l == 0) return sa;
      if (l == 1) return sv;
      if (l == 2) return svs;
      if (l == 3) return sT;
      if (l < 4 + nilyr) return sq;
      if (l < 4 + 2 * nilyr) return sS;
      return sqs;
    };
    auto vname = [&](int j) {
      char b[32];
      if (j >= ncat * ns) {
        std::snprintf(b, sizeof(b), "%s%d", j < ncat * ns + ncat ? "ai" : "vi", (j - ncat * ns) % ncat + 1);
        return std::string(b);
      }
      const int n = j / ns + 1, l = j % ns;
      const char * nm[] = {"a", "v", "vs", "Tsf"};
      if (l < 4) std::snprintf(b, sizeof(b), "%s%d", nm[l], n);
      else if (l < 4 + nilyr) std::snprintf(b, sizeof(b), "q%d_%d", n, l - 3);
      else if (l < 4 + 2 * nilyr) std::snprintf(b, sizeof(b), "S%d_%d", n, l - 3 - nilyr);
      else std::snprintf(b, sizeof(b), "qs%d", n);
      return std::string(b);
    };
    // block vector <-> Column
    auto toCol = [&](const std::vector<double> & y, Column & c) {
      for (int n = 0; n < ncat; ++n) {
        const int o = n * ns;
        double * t = &c.trc[static_cast<size_t>(n) * ntrcr];
        c.a[n] = y[o]; c.v[n] = y[o + 1]; c.vs[n] = y[o + 2]; t[ntTsfc - 1] = y[o + 3];
        for (int k = 0; k < nilyr; ++k) { t[ntQ - 1 + k] = y[o + 4 + k]; t[ntS - 1 + k] = y[o + 4 + nilyr + k]; }
        for (int k = 0; k < nslyr; ++k) t[ntQs - 1 + k] = y[o + 4 + 2 * nilyr + k];
      }
      if (y.size() > static_cast<size_t>(ncat * ns))
        for (int n = 0; n < ncat; ++n) { c.ai[n] = y[ncat * ns + n]; c.vi[n] = y[ncat * ns + ncat + n]; }
    };
    auto toVec = [&](const Column & c) {
      std::vector<double> y(ncat * ns);
      for (int n = 0; n < ncat; ++n) {
        const int o = n * ns;
        const double * t = &c.trc[static_cast<size_t>(n) * ntrcr];
        y[o] = c.a[n]; y[o + 1] = c.v[n]; y[o + 2] = c.vs[n]; y[o + 3] = t[ntTsfc - 1];
        for (int k = 0; k < nilyr; ++k) { y[o + 4 + k] = t[ntQ - 1 + k]; y[o + 4 + nilyr + k] = t[ntS - 1 + k]; }
        for (int k = 0; k < nslyr; ++k) y[o + 4 + 2 * nilyr + k] = t[ntQs - 1 + k];
      }
      return y;
    };
    std::ifstream in(fn);
    std::string line;
    int nrec = 0;
    const int nin = ncat * ns + 2 * ncat, nout = ncat * ns;
    while (std::getline(in, line) && nrec < 20) {
      std::istringstream ss(line);
      double g, n0;
      int k, sb, col;
      ss >> g >> k >> sb >> col >> n0;
      std::vector<double> r;
      double v;
      while (ss >> v) r.push_back(v);
      if (static_cast<int>(r.size()) != icb_itd_reclen()) {
        std::printf("record of length %zu, expected %d\n", r.size(), icb_itd_reclen());
        return 1;
      }
      ++nrec;
      Column x;
      x.a.assign(ncat, 0); x.v.assign(ncat, 0); x.vs.assign(ncat, 0);
      x.ai.assign(ncat, 0); x.vi.assign(ncat, 0);
      x.trc.assign(static_cast<size_t>(ntrcr) * ncat, 0.0);
      toCol(std::vector<double>(r.begin(), r.begin() + nin), x);
      Tf = r[nin];
      std::printf("record %d (step %d substep %d col %d |in| %.2e) gain %.3g, Tf %.3f\n", nrec, k, sb, col, n0, g, Tf);
      for (int n = 0; n < ncat; ++n)
        std::printf("  cat %d: a %.4e ai %.4e  h %.4e hi %.4e  hs %.4e Tsf %.3f\n", n + 1, x.a[n], x.ai[n],
                    x.a[n] > 0 ? x.v[n] / x.a[n] : 0.0, x.ai[n] > 0 ? x.vi[n] / x.ai[n] : 0.0,
                    x.a[n] > 0 ? x.vs[n] / x.a[n] : 0.0, x.trc[static_cast<size_t>(n) * ntrcr + ntTsfc - 1]);
      bool ok;
      const Column ynl = nonlinear(x, ok);
      const auto y0 = toVec(ynl), ym = toVec(mirror(x));
      double em = 0;
      for (int i = 0; i < nout; ++i) em = std::max(em, std::abs(y0[i] - ym[i]) / vscale(i));
      std::printf("  Icepack ran %d, mirror - Icepack (scaled) %.2e\n", ok, em);
      for (int exact = 0; exact <= 1; ++exact) {
        icb_tl_set_exact(exact);
        std::vector<double> J(static_cast<size_t>(nout) * nin);
        for (int j = 0; j < nin; ++j) {
          std::vector<double> e(nin, 0.0);
          e[j] = 1;
          Column d = x;
          toCol(e, d);
          const auto o = toVec(linear(x, d, false));
          for (int i = 0; i < nout; ++i) J[static_cast<size_t>(i) * nin + j] = o[i] * vscale(j) / vscale(i);
        }
        // the largest scaled entries
        std::vector<std::pair<double, int>> big;
        for (size_t l = 0; l < J.size(); ++l) if (std::abs(J[l]) > 3) big.push_back({-std::abs(J[l]), static_cast<int>(l)});
        std::sort(big.begin(), big.end());
        std::printf("  %s: %zu scaled entries > 3\n", exact ? "exact" : "default", big.size());
        int jbig = -1;
        for (size_t b = 0; b < big.size() && b < 12; ++b) {
          const int i = big[b].second / nin, j = big[b].second % nin;
          if (jbig < 0) jbig = j;
          std::printf("    d%s/d%s %.3e\n", vname(i).c_str(), vname(j).c_str(), J[big[b].second]);
        }
        if (exact || jbig < 0) continue;
        // Icepack's response to a step along input jbig, scaled, against the TL's column
        int ibig = big[0].second / nin;
        for (const double eps : {1.0, 1e-2, 1e-4, 1e-6, 1e-8, -1e-8, -1e-6, -1e-4, -1e-2}) {
          std::vector<double> e(nin, 0.0);
          e[jbig] = eps * vscale(jbig);
          Column d = x;
          toCol(e, d);
          for (int n = 0; n < ncat; ++n) for (int l = 0; l < ntrcr; ++l) if (!tlTracer(l)) d.trc[static_cast<size_t>(n) * ntrcr + l] = 0;
          bool okp;
          const auto yp = toVec(nonlinear(axpy(1.0, d, x), okp));
          std::printf("    step %.0e x scale along d%s: Icepack d%s/d%s %.3e, change %.3e, TL change %.3e (ran %d)\n", eps, vname(jbig).c_str(),
                      vname(ibig).c_str(), vname(jbig).c_str(), (yp[ibig] - y0[ibig]) / vscale(ibig) / eps,
                      (yp[ibig] - y0[ibig]) / vscale(ibig), J[static_cast<size_t>(ibig) * nin + jbig] * eps, okp);
        }
      }
      icb_tl_set_exact(0);
    }
    return 0;
  }

  // category bounds (kcatbound 0, 5 categories): 0, 0.64, 1.39, 2.47, 4.57, 9.33 m
  const std::vector<Case> cases = {
      {"growth", {0.20, 0.25, 0.20, 0.15, 0.10}, {0.40, 1.00, 1.90, 3.40, 6.00},
       {0.020, 0.015, 0.010, 0.006, 0.003}},
      {"melt", {0.20, 0.25, 0.20, 0.15, 0.10}, {0.40, 1.00, 1.90, 3.40, 6.00},
       {-0.030, -0.020, -0.015, -0.012, -0.010}},
      {"growth below, melt above", {0.30, 0.25, 0.20, 0.10, 0.05}, {0.35, 1.10, 2.00, 3.60, 5.50},
       {0.015, 0.002, -0.008, -0.012, -0.015}},
      {"growth into an empty category", {0.30, 0.40, 0.0, 0.10, 0.05},
       {0.40, 1.30, 0.0, 3.40, 6.00}, {0.020, 0.030, 0.0, 0.004, 0.002}},
      {"melt below hi_min", {0.10, 0.25, 0.20, 0.10, 0.05}, {0.05, 1.00, 1.90, 3.40, 6.00},
       {-0.046, -0.010, -0.010, -0.010, -0.010}},
      {"growth too fast to remap", {0.20, 0.25, 0.20, 0.15, 0.10},
       {0.40, 1.00, 1.90, 3.40, 6.00}, {0.80, 0.015, 0.010, 0.006, 0.003}, false},
  };
  for (const auto & c : cases) {
    const Column x = state(c);
    bool ok;
    const Column ynl = nonlinear(x, ok);
    report(ok, c.name + ": Icepack's linear_itd ran");
    report(changed(x, ynl) == c.remaps, c.name + (c.remaps ? ": remapped" : ": not remapped"));
    compare(c.name + ": mirror = Icepack", ynl, mirror(x), 1.0e-12);

    // exact TL against the finite difference of Icepack
    icb_tl_set_exact(1);
    const Column d = perturbation(x, false);
    for (const double eps : {1.0e-4}) {
      bool okp, okm;
      const Column p = nonlinear(axpy(eps, d, x), okp), m = nonlinear(axpy(-eps, d, x), okm);
      Column fd = p;
      for (int n = 0; n < ncat; ++n) {
        fd.a[n] = (p.a[n] - m.a[n]) / (2 * eps);
        fd.v[n] = (p.v[n] - m.v[n]) / (2 * eps);
        fd.vs[n] = (p.vs[n] - m.vs[n]) / (2 * eps);
      }
      for (size_t l = 0; l < fd.trc.size(); ++l) fd.trc[l] = (p.trc[l] - m.trc[l]) / (2 * eps);
      report(okp && okm, c.name + ": perturbed runs");
      compare(c.name + ": TL = finite difference", fd, linear(x, d, false), 1.0e-6);
    }

    // adjoint tests
    const Column dx = perturbation(x, true), y = perturbation(x, true);
    for (int ex = 1; ex >= 0; --ex) {
      icb_tl_set_exact(ex);
      Column yy = y;
      std::fill(yy.ai.begin(), yy.ai.end(), 0.0);
      std::fill(yy.vi.begin(), yy.vi.end(), 0.0);
      double m1, m2;
      const double lhs = dot(linear(x, dx, false), yy, false, &m1);
      const double rhs = dot(dx, linear(x, yy, true), true, &m2);
      const double rel = std::abs(lhs - rhs) / std::max(m1 + m2, 1.0e-300);
      char buf[200];
      std::snprintf(buf, sizeof(buf), "%s: adjoint test (%s) %.2e", c.name.c_str(),
                    ex ? "exact" : "default", rel);
      report(rel < 1.0e-12, buf);
    }
    // the default against the exact TL, for an increment of the tracers alone
    Column dtr = dx;
    for (auto * f : {&dtr.a, &dtr.v, &dtr.vs, &dtr.ai, &dtr.vi}) std::fill(f->begin(), f->end(), 0.0);
    icb_tl_set_exact(1);
    const Column le = linear(x, dtr, false);
    icb_tl_set_exact(0);
    const Column ld = linear(x, dtr, false);
    compare(c.name + ": default = exact for a tracer increment", le, ld, 1.0e-14);
  }
  icb_tl_set_exact(0);
  std::printf(failures ? "FAILED\n" : "OK\n");
  return failures ? 1 : 0;
}
