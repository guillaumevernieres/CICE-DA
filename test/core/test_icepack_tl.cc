// The column physics TL (icepack_tl.F90) on single columns, against Icepack itself:
//   TL = central finite difference of Icepack's add_new_ice + lateral_melt (the same branch),
//   to 1e-6 of the response, per variable (a, v, vs, Tsfc, qice, sice);
//   <L dx, y> = <dx, L' y> to 1e-12.
// That is the exact linearization (icb_tl_set_exact(1)). The model's default holds the new ice's
// area and the mixed tracers' weights at the trajectory: its adjoint test, and that it equals
// the exact TL for an increment of the tracers alone (no area, volume or snow increment).
// Cases: frazil at hfrazilmin; frazil thicker than hfrazilmin; frazil capped at hi0max with the
// surplus spread over the categories; no open water (all the frazil spread); lateral melt
// alone; frazil and lateral melt; an empty column freezing (adjoint test only).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "column/IcepackColumns.h"
#include "IceConfig.h"

extern "C" {
int icb_query_int(const char * name);
int icb_tl_reclen();
void icb_tl_set_exact(int flag);
int icb_tl_branch(const double * r, double dt);
void icb_tl_pack_record(const double * a, const double * v, const double * trc, double frzmlt,
                        double sss, double Tf, const double * rsiden, double * r);
void icb_tl_record(const double * r, double dt, int adjoint, double * da, double * dv,
                   double * dvs, double * dtrc);
void icb_tl_nl_column(double dt, double frzmlt, double sss, double Tf, const double * rside,
                      double * a, double * v, double * vs, double * trc);
}

namespace {
using namespace icemodel;

int failures = 0;
void report(bool ok, const std::string & what) {
  std::printf("%-7s %s\n", ok ? "ok" : "FAILED", what.c_str());
  if (!ok) ++failures;
}

int ncat, nilyr, ntrcr, ntTsfc, ntQ, ntS, ntQs, ntAlvl, ntVlvl;

struct Column {
  std::vector<double> a, v, vs, trc;   // trc (ntrcr, ncat), tracer fastest
};

struct Case {
  std::string name;
  std::vector<double> a;
  double frzmlt;
  std::vector<double> rside;
  bool zeroSumArea = false;   // no open water: the area perturbation keeps the total
  bool fd = true;
  int branch = 0;   // icb_tl_branch of the state
};

unsigned long seed = 12345;
double uniform() {   // in [-1, 1)
  seed = seed * 6364136223846793005UL + 1442695040888963407UL;
  return static_cast<double>((seed >> 11) & ((1UL << 53) - 1)) / static_cast<double>(1UL << 52) - 1.0;
}

Column state(const Case & c) {
  const double h[5] = {0.3, 0.9, 1.8, 3.0, 5.0};
  Column x;
  x.a = c.a;
  x.v.resize(ncat);
  x.vs.resize(ncat);
  x.trc.assign(static_cast<size_t>(ntrcr) * ncat, 0.0);
  for (int n = 0; n < ncat; ++n) {
    x.v[n] = x.a[n] * h[n % 5];
    x.vs[n] = x.a[n] * 0.1;
    double * t = &x.trc[static_cast<size_t>(n) * ntrcr];
    t[ntTsfc - 1] = x.a[n] > 0 ? -12.0 + n : -1.8;
    for (int k = 0; k < nilyr; ++k) {
      const double T = -10.0 + 8.0 * (k + 0.5) / nilyr + 0.3 * n;
      const double S = 4.0 + 4.0 * (k + 0.5) / nilyr;
      t[ntS - 1 + k] = x.a[n] > 0 ? S : 0.0;
      t[ntQ - 1 + k] = x.a[n] > 0 ? IcepackColumns::mushyEnthalpy(T, S) : 0.0;
    }
    t[ntQs - 1] = x.a[n] > 0 ? -1.2e8 : 0.0;
    if (ntAlvl > 0) t[ntAlvl - 1] = 1.0;
    if (ntVlvl > 0) t[ntVlvl - 1] = 1.0;
  }
  return x;
}

Column perturbation(const Case & c, const Column & x, bool everywhere) {
  Column d;
  d.a.assign(ncat, 0.0);
  d.v.assign(ncat, 0.0);
  d.vs.assign(ncat, 0.0);
  d.trc.assign(x.trc.size(), 0.0);
  for (int n = 0; n < ncat; ++n) {
    if (!everywhere && x.a[n] <= 0) continue;
    d.a[n] = everywhere ? uniform() : 0.01 * x.a[n] * uniform();
    d.v[n] = everywhere ? uniform() : 0.02 * x.v[n] * uniform();
    d.vs[n] = everywhere ? uniform() : 0.02 * x.vs[n] * uniform();
    double * t = &d.trc[static_cast<size_t>(n) * ntrcr];
    if (everywhere) {
      for (int l = 0; l < ntrcr; ++l) t[l] = uniform();
      continue;
    }
    t[ntTsfc - 1] = 0.3 * uniform();
    for (int k = 0; k < nilyr; ++k) {
      t[ntQ - 1 + k] = 1.0e6 * uniform();
      t[ntS - 1 + k] = 0.2 * uniform();
    }
  }
  if (c.zeroSumArea) {
    double s = 0.0;
    int m = 0;
    for (int n = 0; n < ncat; ++n) {
      if (x.a[n] > 0 || everywhere) {
        s += d.a[n];
        ++m;
      }
    }
    for (int n = 0; n < ncat; ++n) {
      if (x.a[n] > 0 || everywhere) d.a[n] -= s / m;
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
  }
  for (size_t l = 0; l < y.trc.size(); ++l) y.trc[l] += s * d.trc[l];
  return y;
}

const double dt = 300.0, sss = 34.0, Tf = -1.8;

Column nonlinear(const Case & c, Column x) {
  icb_tl_nl_column(dt, c.frzmlt, sss, Tf, c.rside.data(), x.a.data(), x.v.data(), x.vs.data(),
                   x.trc.data());
  return x;
}

Column linear(const Case & c, const Column & x, Column d, bool adjoint) {
  std::vector<double> r(icb_tl_reclen());
  icb_tl_pack_record(x.a.data(), x.v.data(), x.trc.data(), c.frzmlt, sss, Tf, c.rside.data(),
                     r.data());
  icb_tl_record(r.data(), dt, adjoint ? 1 : 0, d.a.data(), d.v.data(), d.vs.data(), d.trc.data());
  return d;
}

double dot(const Column & x, const Column & y) {
  double s = 0.0;
  for (int n = 0; n < ncat; ++n) s += x.a[n] * y.a[n] + x.v[n] * y.v[n] + x.vs[n] * y.vs[n];
  for (size_t l = 0; l < x.trc.size(); ++l) s += x.trc[l] * y.trc[l];
  return s;
}

// worst relative error of TL against the finite difference, per variable group
void compare(const Case & c, const Column & fd, const Column & tl) {
  struct Group { std::string name; std::vector<double> f, t; };
  std::vector<Group> g = {{"aicen"}, {"vicen"}, {"vsnon"}, {"Tsfc"}, {"qice"}, {"sice"}};
  for (int n = 0; n < ncat; ++n) {
    g[0].f.push_back(fd.a[n]); g[0].t.push_back(tl.a[n]);
    g[1].f.push_back(fd.v[n]); g[1].t.push_back(tl.v[n]);
    g[2].f.push_back(fd.vs[n]); g[2].t.push_back(tl.vs[n]);
    const size_t o = static_cast<size_t>(n) * ntrcr;
    g[3].f.push_back(fd.trc[o + ntTsfc - 1]); g[3].t.push_back(tl.trc[o + ntTsfc - 1]);
    for (int k = 0; k < nilyr; ++k) {
      g[4].f.push_back(fd.trc[o + ntQ - 1 + k]); g[4].t.push_back(tl.trc[o + ntQ - 1 + k]);
      g[5].f.push_back(fd.trc[o + ntS - 1 + k]); g[5].t.push_back(tl.trc[o + ntS - 1 + k]);
    }
  }
  for (const auto & gr : g) {
    double scale = 0.0, err = 0.0;
    for (size_t l = 0; l < gr.f.size(); ++l) {
      scale = std::max(scale, std::abs(gr.f[l]));
      err = std::max(err, std::abs(gr.f[l] - gr.t[l]));
    }
    const double rel = scale > 0 ? err / scale : err;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: TL = finite difference, %s (largest %.3e, error %.2e)",
                  c.name.c_str(), gr.name.c_str(), scale, rel);
    report(rel < 1.0e-6 || scale == 0.0, buf);
  }
}
}  // namespace

int main(int argc, char ** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_icepack_tl <ice_in>\n");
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
  ntrcr = icb_query_int("ntrcr");
  ntTsfc = icb_query_int("nt_Tsfc");
  ntQ = icb_query_int("nt_qice");
  ntS = icb_query_int("nt_sice");
  ntQs = icb_query_int("nt_qsno");
  ntAlvl = icb_query_int("nt_alvl");
  ntVlvl = icb_query_int("nt_vlvl");
  const std::vector<double> none(ncat, 0.0);

  std::vector<Case> cases = {
      {"frazil at hfrazilmin", {0.3, 0.2, 0.1, 0.05, 0.05}, 100.0, none, false, true, 11},
      {"thick frazil", {0.5, 0.25, 0.14, 0.05, 0.05}, 500.0, none, false, true, 1},
      {"frazil capped, surplus", {0.5, 0.25, 0.148, 0.05, 0.05}, 500.0, none, false, true, 102},
      {"no open water", {0.5, 0.25, 0.15, 0.05, 0.05}, 300.0, none, true, true, 103},
      {"lateral melt", {0.3, 0.2, 0.1, 0.05, 0.05}, -50.0, {0.01, 0.02, 0.03, 0.0, 0.05},
       false, true, 0},
      {"frazil and lateral melt", {0.5, 0.25, 0.14, 0.05, 0.05}, 500.0,
       {0.01, 0.01, 0.01, 0.01, 0.01}, false, true, 1},
      {"empty column freezing", {0.0, 0.0, 0.0, 0.0, 0.0}, 100.0, none, false, false, 11},
  };
  for (const auto & c : cases) {
    const Column x = state(c);
    {
      std::vector<double> r(icb_tl_reclen());
      icb_tl_pack_record(x.a.data(), x.v.data(), x.trc.data(), c.frzmlt, sss, Tf, c.rside.data(),
                         r.data());
      const int b = icb_tl_branch(r.data(), dt);
      report(b == c.branch, c.name + ": branch " + std::to_string(b) + " (expected " +
                                std::to_string(c.branch) + ")");
    }
    icb_tl_set_exact(1);
    if (c.fd) {
      const Column d = perturbation(c, x, false);
      const double eps = 1.0e-4;
      const Column p = nonlinear(c, axpy(eps, d, x)), m = nonlinear(c, axpy(-eps, d, x));
      Column fd = p;
      for (int n = 0; n < ncat; ++n) {
        fd.a[n] = (p.a[n] - m.a[n]) / (2 * eps);
        fd.v[n] = (p.v[n] - m.v[n]) / (2 * eps);
        fd.vs[n] = (p.vs[n] - m.vs[n]) / (2 * eps);
      }
      for (size_t l = 0; l < fd.trc.size(); ++l) fd.trc[l] = (p.trc[l] - m.trc[l]) / (2 * eps);
      compare(c, fd, linear(c, x, d, false));
    }
    const Column dx = perturbation(c, x, true), y = perturbation(c, x, true);
    for (int ex = 1; ex >= 0; --ex) {
      icb_tl_set_exact(ex);
      const double lhs = dot(linear(c, x, dx, false), y), rhs = dot(dx, linear(c, x, y, true));
      const double rel = std::abs(lhs - rhs) / std::max(std::abs(lhs), 1.0e-300);
      char buf[200];
      std::snprintf(buf, sizeof(buf), "%s: adjoint test (%s) %.2e", c.name.c_str(),
                    ex ? "exact" : "default", rel);
      report(rel < 1.0e-12, buf);
    }
    // the default against the exact TL, for an increment of the tracers alone
    Column dtr = dx;
    std::fill(dtr.a.begin(), dtr.a.end(), 0.0);
    std::fill(dtr.v.begin(), dtr.v.end(), 0.0);
    std::fill(dtr.vs.begin(), dtr.vs.end(), 0.0);
    icb_tl_set_exact(1);
    const Column le = linear(c, x, dtr, false);
    icb_tl_set_exact(0);
    const Column ld = linear(c, x, dtr, false);
    double num = 0, den = 0;
    for (size_t l = 0; l < le.trc.size(); ++l) {
      num += (le.trc[l] - ld.trc[l]) * (le.trc[l] - ld.trc[l]);
      den += le.trc[l] * le.trc[l];
    }
    for (int n = 0; n < ncat; ++n) {
      num += (le.a[n] - ld.a[n]) * (le.a[n] - ld.a[n]) + (le.v[n] - ld.v[n]) * (le.v[n] - ld.v[n]);
      den += le.a[n] * le.a[n] + le.v[n] * le.v[n];
    }
    const double rd = std::sqrt(num / std::max(den, 1.0e-300));
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s: default = exact for a tracer increment, %.2e",
                  c.name.c_str(), rd);
    report(rd < 1.0e-14, buf);
  }
  std::printf(failures ? "FAILED\n" : "OK\n");
  return failures ? 1 : 0;
}
