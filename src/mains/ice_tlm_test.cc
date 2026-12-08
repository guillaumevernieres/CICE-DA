// ice_tlm_test.x config.yaml
//
// Tests of the linear model (IceLinearModel) over a window: the trajectory from the initial
// condition, then
//   adjoint     dot-product test of the whole window: |<M dx, dy> - <dx, M' dy>| / |<M dx, dy>|
//               below 1e-10, with random dx (amplitude per field 1% of the trajectory's rms) and dy with the
//               inverse amplitudes, so that every field counts
//   gradient    of the incremental cost J(dx) = 1/2 |M dx - b|^2_W (W the inverse squared
//               amplitudes), gradient M' W (M dx - b): (J(dx + a h) - J(dx)) / (a <grad, h>)
//               for a = 1e-1 ... 1e-7, which must tend to 1 (linearly in a; |ratio - 1| below
//               1e-5 at the smallest)
//   nonlinear   (with a perturbation d, CICE restart layout) the TL against the
//               full nonlinear model: the odd part (M(x + d) - M(x - d)) / 2 of the nonlinear
//               response at the end of the window against M d (repair members: true repairs
//               x +- d first, and M d and persistence take the repaired x + d minus x), and
//               against persistence (d), as
//               explained fractions 1 - |D - P|^2 / |D|^2 per field; the tracers count where
//               the category has an area above 1e-4 in the trajectory and both members.
//               With check hours: [1, 6, 24] also, at those hours, the totals over the
//               categories of a, v, vs by regime (pack, edge; north, south), for the one-sided
//               response M(x + d) - M(x) (an analysis increment) and the odd part: explained
//               fractions of the TL and persistence, and their rms ratio to the response
//
// YAML: geometry, initial condition, model as for ice_forecast.x; window length (PT6H);
// linear model: {column physics: none}; perturbation: {io: {...}} (optional; perturbation is a
// state: true reads a state, e.g. an analysis, and d is its repaired difference from the initial
// condition); check hours; repair members; perturbed fields; output: <file.json>.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Application.h"
#include "oops/runs/Run.h"
#include "oops/util/Duration.h"
#include "oops/util/Logger.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"
#include "ijedi/Increment/Increment.h"
#include "ijedi/State/State.h"
#include "mist/base/ModelAuxControl.h"
#include "mist/base/ModelAuxIncrement.h"
#include "oops/base/Variables.h"

#include "util/Calendar.h"
#include "IceLinearModel.h"
#include "column/IcepackColumns.h"
#include "state/StateRepair.h"
#include "IceMeshFromGeometry.h"
#include "IceModel.h"
#include "IceTlm.h"
#include "StateMapper.h"

namespace icemodel {

namespace {

void copyField(const atlas::Field & src, atlas::Field & dst) {
  const auto s = atlas::array::make_view<const double, 2>(src);
  auto d = atlas::array::make_view<double, 2>(dst);
  for (idx_t n = 0; n < s.shape(0); ++n) {
    for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
  }
}

/// Per check hour, target (nonlinear: prognostic velocities; frozen: the trajectory's) and
/// regime (the trajectory's total area at that hour: all >= 0.15, pack > 0.95, edge 0.15 to 0.95;
/// north, south), for the totals over the categories of a, v and vs: the explained fraction
/// 1 - |D - P|^2 / |D|^2 and the amplitude ratio rms P / rms D of the TL (P = M d) and of
/// persistence (P = d), for the one-sided response D = M(x + d) - M(x) and the odd part
/// (M(x + d) - M(x - d)) / 2. The scores are written to the log and to js.
void regimeScores(const IceMesh & mesh, const IceDims & dims, const std::vector<int> & steps,
                  long tstep, const std::vector<std::vector<atlas::FieldSet>> & snaps,
                  const std::vector<atlas::FieldSet> & tl, const IceState & d,
                  const eckit::mpi::Comm & comm, std::ostringstream & js) {
  const auto & owned = mesh.ownedNodes();
  const char * fields[3] = {"aicen", "vicen", "vsnon"};
  const char * names[3] = {"a", "v", "vs"};
  const char * regimes[5] = {"all", "pack north", "edge north", "pack south", "edge south"};
  auto total = [&](const atlas::FieldSet & fs, const char * f, idx_t i) {
    const auto v = atlas::array::make_view<const double, 2>(fs.field(f));
    double s = 0.0;
    for (int c = 0; c < dims.ncat; ++c) s += v(i, c);
    return s;
  };
  auto totalState = [&](const IceState & st, const char * f, idx_t i) {
    const auto v = atlas::array::make_view<const double, 2>(st.field(f));
    double s = 0.0;
    for (int c = 0; c < dims.ncat; ++c) s += v(i, c);
    return s;
  };
  js << ", \"regimes\": {";
  for (size_t h = 0; h < steps.size(); ++h) {
    const double hour = steps[h] * tstep / 3600.0;
    js << (h ? ", " : "") << "\"" << hour << "\": {";
    for (int target = 0; target < 2; ++target) {
      const int ip = target * 3, im = ip + 1, ib = ip + 2;
      const char * tname = target == 0 ? "nonlinear" : "frozen";
      js << (target ? ", " : "") << "\"" << tname << "\": {";
      for (int r = 0; r < 5; ++r) {
        js << (r ? ", " : "") << "\"" << regimes[r] << "\": {";
        for (int q = 0; q < 3; ++q) {
          // sums: n, |D1|^2, |D1 - T|^2, |D1 - d|^2, |D|^2, |D - T|^2, |D - d|^2, |T|^2, |d|^2
          double s[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
          for (const idx_t i : owned) {
            if (mesh.tmask(i) < 0.5) continue;
            const double ab = total(snaps[ib][h], "aicen", i);
            if (ab < 0.15) continue;
            const bool north = mesh.lat(i) > 0.0;
            const bool pack = ab > 0.95;
            if (r > 0 && (north != (r <= 2) || pack != (r % 2 == 1))) continue;
            const double xp = total(snaps[ip][h], fields[q], i);
            const double xm = total(snaps[im][h], fields[q], i);
            const double xb = total(snaps[ib][h], fields[q], i);
            const double T = total(tl[h], fields[q], i);
            const double P = totalState(d, fields[q], i);
            const double D1 = xp - xb, D = 0.5 * (xp - xm);
            if (!std::isfinite(D1) || !std::isfinite(D) || !std::isfinite(T)) continue;
            s[0] += 1.0;
            s[1] += D1 * D1;
            s[2] += (D1 - T) * (D1 - T);
            s[3] += (D1 - P) * (D1 - P);
            s[4] += D * D;
            s[5] += (D - T) * (D - T);
            s[6] += (D - P) * (D - P);
            s[7] += T * T;
            s[8] += P * P;
          }
          comm.allReduceInPlace(s, 9, eckit::mpi::sum());
          auto ex = [](double num, double den) { return den > 0.0 ? 1.0 - num / den : 0.0; };
          auto ratio = [](double a, double b) { return b > 0.0 ? std::sqrt(a / b) : 0.0; };
          const double e1T = ex(s[2], s[1]), e1P = ex(s[3], s[1]);
          const double eoT = ex(s[5], s[4]), eoP = ex(s[6], s[4]);
          const double gT = ratio(s[7], s[1]), gP = ratio(s[8], s[1]);
          oops::Log::info() << std::setprecision(4) << "ice_tlm_test: +" << hour << " h " << tname
                            << " " << regimes[r] << " total " << names[q] << " (n " << s[0]
                            << "): explained one-sided TL " << e1T << " persistence " << e1P
                            << ", odd TL " << eoT << " persistence " << eoP
                            << "; rms ratio to M(x+d)-M(x): TL " << gT << " persistence " << gP
                            << std::endl;
          js << (q ? ", " : "") << "\"" << names[q] << "\": {\"n\": " << s[0]
             << ", \"one-sided\": [" << e1T << ", " << e1P << "], \"odd\": [" << eoT << ", "
             << eoP << "], \"rms ratio\": [" << gT << ", " << gP << "]}";
        }
        js << "}";
      }
      js << "}";
    }
    js << "}";
  }
  js << "}";
}

}  // namespace

class IceTlmTest : public oops::Application {
 public:
  explicit IceTlmTest(const eckit::mpi::Comm & comm = oops::mpi::world()) : Application(comm) {}

  int execute(const eckit::Configuration & conf) const override {
    const eckit::mpi::Comm & comm = getComm();
    const ijedi::Geometry geom(conf.getSubConfiguration("geometry"), comm);
    const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom);
    const IceDims dims{mom6.nSeaIceCategories(), mom6.nSeaIceLayers(), mom6.nSnowLayers()};
    const StateMapper mapper(dims);

    eckit::LocalConfiguration ic = conf.getSubConfiguration("initial condition");
    if (!ic.has("state variables")) ic.set("state variables", mapper.variableNames());
    ijedi::State xx(geom, ic);
    const util::DateTime t0dt = xx.validTime();
    const Time t0 = parseIso(t0dt.toString());

    eckit::LocalConfiguration mconf = conf.getSubConfiguration("model");
    if (!mconf.has("restart")) {
      const eckit::LocalConfiguration icIo = ic.getSubConfiguration("io");
      eckit::LocalConfiguration r;
      r.set("datapath", icIo.getString("datapath", "."));
      r.set("restart_file", icIo.getString("restart_file"));
      mconf.set("restart", r);
    }
    IceModel model(geom, mconf);
    model.initialize(xx);
    IceState & work = model.workState();
    const IceMesh & mesh = work.mesh();
    const auto & owned = mesh.ownedNodes();
    const long tstep = std::lround(model.timeResolution().toSeconds());
    const util::Duration window(conf.getString("window length", "PT6H"));
    const int nsteps = static_cast<int>(window.toSeconds() / tstep);

    atlas::FieldSet x0;
    for (const auto & f : work.fields()) {
      atlas::Field c = mesh.createField(f.name(), f.shape(1));
      copyField(f, c);
      x0.add(c);
    }

    // the trajectory
    const auto c0 = std::chrono::steady_clock::now();
    IceLinearModel lm(model, LinearModelConfig::fromConfig(conf.getSubConfiguration("linear model")));
    lm.setTrajectory(t0, nsteps);
    const double wTraj = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    const std::vector<std::string> & fields = lm.fields();

    // amplitudes: 1% of the trajectory's rms of each field (wet cells with nonzero values)
    std::vector<double> amp(fields.size(), 1.0);
    for (size_t f = 0; f < fields.size(); ++f) {
      const auto v = atlas::array::make_view<const double, 2>(x0.field(fields[f]));
      double s = 0.0, n = 0.0;
      for (const idx_t i : owned) {
        for (idx_t l = 0; l < v.shape(1); ++l) {
          if (v(i, l) != 0.0) {
            s += v(i, l) * v(i, l);
            n += 1.0;
          }
        }
      }
      comm.allReduceInPlace(s, eckit::mpi::sum());
      comm.allReduceInPlace(n, eckit::mpi::sum());
      amp[f] = n > 0.0 && s > 0.0 ? 0.01 * std::sqrt(s / n) : 1.0e-3;
    }
    auto random = [&](IceState & d, std::uint64_t seed, double power) {
      for (size_t f = 0; f < fields.size(); ++f) {
        auto v = atlas::array::make_view<double, 2>(d.field(fields[f]));
        for (const idx_t i : owned) {
          for (idx_t l = 0; l < v.shape(1); ++l) {
            std::mt19937_64 gen(seed * 1000003ULL
                                + static_cast<std::uint64_t>(mesh.globalIndex(i)) * 131ULL
                                + f * 17ULL + l);
            std::normal_distribution<double> nd;
            v(i, l) = mesh.tmask(i) > 0.5 ? std::pow(amp[f], power) * nd(gen) : 0.0;
          }
        }
      }
    };
    auto zero = [&](IceState & d) {
      for (const auto & f : fields) atlas::array::make_view<double, 2>(d.field(f)).assign(0.0);
    };
    // <a, W b> with W = diag(w^power), w the inverse squared amplitudes
    auto dot = [&](const IceState & a, const IceState & b, double power) {
      double s = 0.0;
      for (size_t f = 0; f < fields.size(); ++f) {
        const double w = std::pow(1.0 / (amp[f] * amp[f]), power);
        const auto fa = atlas::array::make_view<const double, 2>(a.field(fields[f]));
        const auto fb = atlas::array::make_view<const double, 2>(b.field(fields[f]));
        for (const idx_t i : owned) {
          for (idx_t l = 0; l < fa.shape(1); ++l) s += w * fa(i, l) * fb(i, l);
        }
      }
      comm.allReduceInPlace(s, eckit::mpi::sum());
      return s;
    };
    auto copyInc = [&](const IceState & a, IceState & b) {
      for (const auto & f : fields) {
        atlas::Field d = b.field(f);
        copyField(a.field(f), d);
      }
    };
    auto axpy = [&](double alpha, const IceState & a, IceState & b) {
      for (const auto & f : fields) {
        const auto fa = atlas::array::make_view<const double, 2>(a.field(f));
        auto fb = atlas::array::make_view<double, 2>(b.field(f));
        for (const idx_t i : owned) {
          for (idx_t l = 0; l < fa.shape(1); ++l) fb(i, l) += alpha * fa(i, l);
        }
      }
    };

    std::ostringstream js;
    js << std::setprecision(10) << "{\"steps\": " << nsteps << ", \"trajectory seconds\": "
       << wTraj;
    int failures = 0;

    // adjoint test
    IceState dx(mesh, dims), dy(mesh, dims), mdx(mesh, dims), mty(mesh, dims);
    random(dx, 1, 1.0);
    random(dy, 2, -1.0);
    copyInc(dx, mdx);
    auto ct = std::chrono::steady_clock::now();
    lm.forecastTL(mdx);
    const double wTL = std::chrono::duration<double>(std::chrono::steady_clock::now() - ct).count();
    copyInc(dy, mty);
    ct = std::chrono::steady_clock::now();
    lm.forecastAD(mty);
    const double wAD = std::chrono::duration<double>(std::chrono::steady_clock::now() - ct).count();
    const double lhs = dot(mdx, dy, 0.0), rhs = dot(dx, mty, 0.0);
    const double adj = std::abs(lhs - rhs) / std::abs(lhs);
    {
      // the largest terms of each sum, per field
      for (size_t f = 0; f < fields.size(); ++f) {
        double sl = 0, sr = 0, ml = 0, mr = 0;
        const auto a1 = atlas::array::make_view<const double, 2>(mdx.field(fields[f]));
        const auto b1 = atlas::array::make_view<const double, 2>(dy.field(fields[f]));
        const auto a2 = atlas::array::make_view<const double, 2>(dx.field(fields[f]));
        const auto b2 = atlas::array::make_view<const double, 2>(mty.field(fields[f]));
        for (const idx_t i : owned) {
          for (idx_t l = 0; l < a1.shape(1); ++l) {
            sl += a1(i, l) * b1(i, l);
            sr += a2(i, l) * b2(i, l);
            ml = std::max(ml, std::abs(a1(i, l) * b1(i, l)));
            mr = std::max(mr, std::abs(a2(i, l) * b2(i, l)));
          }
        }
        comm.allReduceInPlace(sl, eckit::mpi::sum());
        comm.allReduceInPlace(sr, eckit::mpi::sum());
        comm.allReduceInPlace(ml, eckit::mpi::max());
        comm.allReduceInPlace(mr, eckit::mpi::max());
        oops::Log::info() << "ice_tlm_test: adjoint test terms " << fields[f] << ": " << sl
                          << " " << sr << " largest " << ml << " " << mr << std::endl;
      }
    }
    oops::Log::info() << "ice_tlm_test: adjoint test <M dx, dy> = " << lhs << ", <dx, M' dy> = "
                      << rhs << ", relative difference " << adj << "; TL " << wTL
                      << " s, adjoint " << wAD << " s over the window" << std::endl;
    // round-off accumulates over the window's substeps, with field amplitudes over 14 orders
    failures += adj < 1.0e-10 ? 0 : 1;
    js << ", \"adjoint test\": " << adj << ", \"TL seconds\": " << wTL << ", \"AD seconds\": "
       << wAD;

    // gradient test of J(dx) = 1/2 |M dx - b|^2_W
    IceState b(mesh, dims), h(mesh, dims), r(mesh, dims), g(mesh, dims), tmp(mesh, dims);
    random(b, 3, 1.0);
    random(h, 4, 1.0);
    auto cost = [&](const IceState & x) {
      copyInc(x, r);
      lm.forecastTL(r);
      axpy(-1.0, b, r);
      return 0.5 * dot(r, r, 1.0);
    };
    const double J0 = cost(dx);
    // gradient: M' W (M dx - b)
    copyInc(dx, r);
    lm.forecastTL(r);
    axpy(-1.0, b, r);
    copyInc(r, g);
    for (size_t f = 0; f < fields.size(); ++f) {
      auto v = atlas::array::make_view<double, 2>(g.field(fields[f]));
      const double w = 1.0 / (amp[f] * amp[f]);
      for (const idx_t i : owned) {
        for (idx_t l = 0; l < v.shape(1); ++l) v(i, l) *= w;
      }
    }
    lm.forecastAD(g);
    const double gh = dot(g, h, 0.0);
    js << ", \"gradient test\": [";
    double best = 1.0e30;
    for (int e = 1; e <= 7; ++e) {
      const double a = std::pow(10.0, -e);
      copyInc(dx, tmp);
      axpy(a, h, tmp);
      const double ratio = (cost(tmp) - J0) / (a * gh);
      best = std::min(best, std::abs(ratio - 1.0));
      oops::Log::info() << "ice_tlm_test: gradient test, a = " << a << ": ratio " << ratio
                        << ", |ratio - 1| " << std::abs(ratio - 1.0) << std::endl;
      js << (e > 1 ? ", " : "") << "[" << a << ", " << ratio << "]";
    }
    js << "]";
    failures += best < 1.0e-5 ? 0 : 1;

    // TL against the nonlinear model
    if (conf.has("perturbation")) {
      eckit::LocalConfiguration pc = conf.getSubConfiguration("perturbation");
      pc.set("date", t0dt.toString());
      if (!pc.has("state variables")) pc.set("state variables", mapper.variableNames());
      const ijedi::State dxs(geom, pc);
      IceState dfull(model.mesh(), dims), d(mesh, dims);
      mapper.toIce(dxs.fieldSet(), dfull);
      zero(d);
      // perturbation is a state (an analysis): d = repaired analysis - repaired initial
      // condition, every field (StateRepair, as the model's repair of its initial State)
      const bool isState = conf.getBool("perturbation is a state", false);
      if (isState) {
        const double minArea = conf.getDouble("repair min area", 1.0e-6);
        IceState bfull(model.mesh(), dims);
        mapper.toIce(xx.fieldSet(), bfull);
        RepairReport ra = repairState(dfull, minArea), rb = repairState(bfull, minArea);
        ra.allReduce(comm);
        rb.allReduce(comm);
        oops::Log::info() << "ice_tlm_test: repair of the perturbation state: " << ra.str()
                          << "; of the initial condition: " << rb.str() << std::endl;
        for (const auto & f : bfull.fields()) {
          const auto b = atlas::array::make_view<const double, 2>(f);
          auto a = atlas::array::make_view<double, 2>(dfull.field(f.name()));
          for (idx_t n = 0; n < b.shape(0); ++n) {
            for (idx_t l = 0; l < b.shape(1); ++l) a(n, l) -= b(n, l);
          }
        }
      }
      // perturbed fields (default: the column variables; a state: every transported field)
      const std::vector<std::string> pert = conf.getStringVector(
          "perturbed fields",
          isState ? fields
                  : std::vector<std::string>{"aicen", "vicen", "vsnon", "Tsfcn", "qice", "sice",
                                             "qsno"});
      if (model.subgrid() != nullptr) {
        model.subgrid()->toSub().execute(dfull.fields(), d.fields(), pert);
      } else {
        for (const auto & f : pert) {
          atlas::Field dd = d.field(f);
          copyField(dfull.field(f), dd);
        }
      }
      // the nonlinear model from x +- d: prognostic velocities (the full model) and frozen
      // velocities (the trajectory's, recorded by setTrajectory: the TL's own target)
      IceState xp(mesh, dims), xm(mesh, dims), xb(mesh, dims);
      IceState fp(mesh, dims), fm(mesh, dims), fb(mesh, dims);
      // check hours: aicen, vicen, vsnon of every run after those model steps
      std::vector<int> checkSteps;
      for (const int hr : conf.getIntVector("check hours", {})) {
        const int ks = static_cast<int>(std::lround(hr * 3600.0 / tstep));
        if (ks < 1 || ks > nsteps) throw eckit::UserError("ice_tlm_test: check hour outside the window", Here());
        checkSteps.push_back(ks);
      }
      const std::vector<std::string> checkFields = {"aicen", "vicen", "vsnon"};
      auto keep = [&](const IceState & st) {
        atlas::FieldSet fs;
        for (const auto & fn : checkFields) {
          atlas::Field c = mesh.createField(fn, st.field(fn).shape(1));
          copyField(st.field(fn), c);
          fs.add(c);
        }
        return fs;
      };
      // [run][check]
      std::vector<std::vector<atlas::FieldSet>> snaps(6);
      bool minusFailed[2] = {false, false};
      // repair members: x +- d are repaired (StateRepair) before their runs, and the TL and
      // persistence get the repaired x + d minus x (an analysis increment as the model sees it)
      const bool repairMembers = conf.getBool("repair members", false);
      IceState dEff(mesh, dims);
      zero(dEff);
      // the runs in the order x + d, x, x - d (the control before the run that may abort)
      for (int sg : {0, 2, 1, 3, 5, 4}) {
        model.setVelocityMode(sg < 3 ? IceStepper::VelocityMode::prognostic
                                     : IceStepper::VelocityMode::replay);
        for (const auto & f : x0) {
          atlas::Field w = work.field(f.name());
          copyField(f, w);
        }
        const double alpha = sg % 3 == 0 ? 1.0 : sg % 3 == 1 ? -1.0 : 0.0;
        axpy(alpha, d, work);
        if (repairMembers && alpha != 0.0) {
          // x +- d made a state Icepack can step, as the model's repair of an analysis
          RepairReport rr = repairState(work, conf.getDouble("repair min area", 1.0e-6));
          rr.allReduce(comm);
          oops::Log::info() << "ice_tlm_test: repair of x " << (alpha > 0 ? "+" : "-")
                            << " d: " << rr.str() << std::endl;
          if (sg == 0) {
            // the perturbation the TL and persistence get: repaired x + d minus x
            for (const auto & fn : fields) {
              const auto w = atlas::array::make_view<const double, 2>(work.field(fn));
              const auto x = atlas::array::make_view<const double, 2>(x0.field(fn));
              auto e = atlas::array::make_view<double, 2>(dEff.field(fn));
              for (idx_t n = 0; n < w.shape(0); ++n) {
                for (idx_t l = 0; l < w.shape(1); ++l) e(n, l) = w(n, l) - x(n, l);
              }
            }
          }
        }
        model.restartWork(t0);
        try {
          for (int k = 0; k < nsteps; ++k) {
            model.stepWork(t0 + k * tstep);
            if (std::find(checkSteps.begin(), checkSteps.end(), k + 1) != checkSteps.end()) {
              snaps[sg].push_back(keep(work));
            }
          }
        } catch (const IcepackAbort & e) {
          // x - d of an analysis increment may not be a valid state: its runs are replaced by
          // the control's (the odd scores are then those of (M(x + d) - M(x)) / 2)
          if (sg % 3 != 1) throw;
          oops::Log::info() << "ice_tlm_test: the run from x - d aborted (" << e.what()
                            << "): odd scores are invalid" << std::endl;
          minusFailed[sg / 3] = true;
          snaps[sg].clear();
          continue;
        }
        IceState * outs[6] = {&xp, &xm, &xb, &fp, &fm, &fb};
        IceState & out = *outs[sg];
        for (const auto & f : work.fields()) {
          atlas::Field o = out.field(f.name());
          copyField(f, o);
        }
      }
      for (int t = 0; t < 2; ++t) {
        if (!minusFailed[t]) continue;
        IceState & m = t == 0 ? xm : fm;
        const IceState & b = t == 0 ? xb : fb;
        for (const auto & f : b.fields()) {
          atlas::Field o = m.field(f.name());
          copyField(f, o);
        }
        snaps[3 * t + 1] = snaps[3 * t + 2];
      }
      if (repairMembers) copyInc(dEff, d);
      IceState md(mesh, dims);
      copyInc(d, md);
      lm.forecastTL(md);
      for (int target = 0; target < 2; ++target) {
        const IceState & XP = target == 0 ? xp : fp;
        const IceState & XM = target == 0 ? xm : fm;
        const IceState & XB = target == 0 ? xb : fb;
        const char * tname = target == 0 ? "nonlinear" : "nonlinear frozen velocities";
        const auto ab = atlas::array::make_view<const double, 2>(XB.field("aicen"));
        const auto ap = atlas::array::make_view<const double, 2>(XP.field("aicen"));
        const auto am = atlas::array::make_view<const double, 2>(XM.field("aicen"));
        js << ", \"" << tname << "\": {";
        for (size_t f = 0; f < fields.size(); ++f) {
          const auto P = atlas::array::make_view<const double, 2>(XP.field(fields[f]));
          const auto M = atlas::array::make_view<const double, 2>(XM.field(fields[f]));
          const auto T = atlas::array::make_view<const double, 2>(md.field(fields[f]));
          const auto D0 = atlas::array::make_view<const double, 2>(d.field(fields[f]));
          const bool base = f < 3;
          const int per = static_cast<int>(P.shape(1)) / dims.ncat;
          double s[3] = {0.0, 0.0, 0.0};   // |D|^2, |D - M d|^2, |D - d|^2
          for (const idx_t i : owned) {
            for (idx_t l = 0; l < P.shape(1); ++l) {
              const int k = static_cast<int>(l) / std::max(per, 1);
              if (!base && (ab(i, k) < 1.0e-4 || ap(i, k) < 1.0e-4 || am(i, k) < 1.0e-4)) continue;
              const double D = 0.5 * (P(i, l) - M(i, l));
              if (!std::isfinite(D)) continue;
              s[0] += D * D;
              s[1] += (D - T(i, l)) * (D - T(i, l));
              s[2] += (D - D0(i, l)) * (D - D0(i, l));
            }
          }
          comm.allReduceInPlace(s, 3, eckit::mpi::sum());
          const double eTL = s[0] > 0.0 ? 1.0 - s[1] / s[0] : 0.0;
          const double eP = s[0] > 0.0 ? 1.0 - s[2] / s[0] : 0.0;
          oops::Log::info() << "ice_tlm_test: " << tname << ": " << fields[f]
                            << " explained, TL " << eTL << ", persistence " << eP << std::endl;
          js << (f ? ", " : "") << "\"" << fields[f] << "\": [" << eTL << ", " << eP << "]";
        }
        js << "}";
      }
      if (!checkSteps.empty()) {
        // the TL of d step by step, kept at the check hours
        IceState md(mesh, dims);
        copyInc(d, md);
        std::vector<atlas::FieldSet> tl;
        for (int k = 0; k < nsteps; ++k) {
          lm.stepTL(k, md);
          if (std::find(checkSteps.begin(), checkSteps.end(), k + 1) != checkSteps.end()) {
            tl.push_back(keep(md));
          }
        }
        regimeScores(mesh, dims, checkSteps, tstep, snaps, tl, d, comm, js);
      }
    }
    // the i-JEDI adapter (IceTlm): its own trajectory, stepped on ijedi::Increments; the
    // dot-product test through stepTL / stepAD and the time bookkeeping
    if (conf.getBool("jedi adapter", false)) {
      eckit::LocalConfiguration aconf;
      aconf.set("model", mconf);
      aconf.set("linear model", conf.getSubConfiguration("linear model"));
      aconf.set("window length", conf.getString("window length", "PT6H"));
      IceTlm tlm(geom, aconf);
      ijedi::State x(geom, ic), xlr(geom, ic);
      const mist::ModelAuxControl maux(geom, eckit::LocalConfiguration());
      mist::ModelAuxIncrement iaux(geom, eckit::LocalConfiguration());
      tlm.setTrajectory(x, xlr, maux);
      const oops::Variables vars(mapper.variableNames());
      const util::DateTime tEnd = t0dt + util::Duration(nsteps * tstep);
      ijedi::Increment ix(geom, vars, t0dt), iy(geom, vars, tEnd);
      auto fill = [&](ijedi::Increment & inc, int seed, double power) {
        for (auto & f : inc.fieldSet()) {
          const auto xs = atlas::array::make_view<const double, 2>(x.fieldSet().field(f.name()));
          double s2 = 0.0, nn = 0.0;
          for (idx_t n = 0; n < xs.shape(0); ++n) {
            for (idx_t l = 0; l < xs.shape(1); ++l) {
              if (xs(n, l) != 0.0) {
                s2 += xs(n, l) * xs(n, l);
                nn += 1.0;
              }
            }
          }
          comm.allReduceInPlace(s2, eckit::mpi::sum());
          comm.allReduceInPlace(nn, eckit::mpi::sum());
          const double a = nn > 0.0 && s2 > 0.0 ? 0.01 * std::sqrt(s2 / nn) : 1.0e-3;
          auto v = atlas::array::make_view<double, 2>(f);
          std::mt19937_64 gen(seed * 7919ULL + comm.rank() * 104729ULL
                              + std::hash<std::string>{}(f.name()));
          std::normal_distribution<double> nd;
          for (idx_t n = 0; n < v.shape(0); ++n) {
            for (idx_t l = 0; l < v.shape(1); ++l) v(n, l) = xs(n, l) != 0.0 ? std::pow(a, power) * nd(gen) : 0.0;
          }
        }
      };
      fill(ix, 11, 1.0);
      fill(iy, 12, -1.0);
      ijedi::Increment mx(ix), my(iy);
      for (int k = 0; k < nsteps; ++k) tlm.stepTL(mx, iaux);
      for (int k = 0; k < nsteps; ++k) tlm.stepAD(my, iaux);
      const bool times = mx.validTime() == tEnd && my.validTime() == t0dt;
      const double l2 = mx.dot_product_with(iy), r2 = ix.dot_product_with(my);
      const double adj2 = std::abs(l2 - r2) / std::abs(l2);
      oops::Log::info() << "ice_tlm_test: i-JEDI adapter: <M dx, dy> = " << l2
                        << ", <dx, M' dy> = " << r2 << ", relative difference " << adj2
                        << "; valid times " << (times ? "ok" : "wrong") << std::endl;
      failures += adj2 < 1.0e-10 && times ? 0 : 1;
      js << ", \"adapter adjoint test\": " << adj2;
    }
    js << ", \"failures\": " << failures << "}";
    if (comm.rank() == 0) std::ofstream(conf.getString("output")) << js.str() << std::endl;
    oops::Log::info() << "ice_tlm_test: " << (failures ? "FAILED" : "OK") << std::endl;
    return failures ? 1 : 0;
  }

 private:
  std::string appname() const override { return "icemodel::IceTlmTest"; }
};

}  // namespace icemodel

int main(int argc, char ** argv) {
  oops::Run run(argc, argv);
  icemodel::IceTlmTest app;
  return run.execute(app);
}
