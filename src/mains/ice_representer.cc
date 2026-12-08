// ice_representer.x config.yaml
//
// Adjoint sensitivity of one value at the end of a window (TL plan, after phase 4): with e an
// impulse on one variable of one cell at the end of the window, g = M' e at the initial time,
// M the linear model of the window (IceLinearModel). g is the gradient of that final value with
// respect to the whole initial state: the shape of a 4D-Var increment with B = I.
//
// YAML: geometry, initial condition, model as for ice_forecast.x; window length (PT24H);
// linear model (LinearModelConfig); impulse: {variable: aicen, category: 1 (1-based),
// value: 1, name: impulse, i: .., j: .. (optional: without them the Arctic cell, lat > 70, with
// the largest area of the category at the end of the window among those with a total area of
// 0.5-0.95 and an ice speed of at least min speed (0 m/s); with select: speed, the fastest ice
// among those whose category area is at least min area (0.3))}, or impulses: [a list of those;
// one without a cell is skipped]; output directory.
//
// Output, per impulse in <output directory>/<impulse>_<column physics>/, in the layout
// of read_perturb.py (fields.txt, nodes.<task>.i8, arrays [level][cell]): x0.<task>.f8 and
// xend.<task>.f8 (the trajectory at the start and the end), g.<task>.f8 (M' e), mg.<task>.f8
// (M g at the end), and impulse.json: the cell, its ice speed, the norms of the adjoint
// increment after every step, the dot-product test over the window, <M g, e> against |g|^2, and
// the wall times.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
#include "ijedi/State/State.h"

#include "util/Calendar.h"
#include "IceLinearModel.h"
#include "IceMeshFromGeometry.h"
#include "IceModel.h"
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

template <typename T>
void writeRaw(const std::string & path, const std::vector<T> & x) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char *>(x.data()), x.size() * sizeof(T));
  if (!f) throw eckit::UserError("ice_representer: cannot write " + path, Here());
}

}  // namespace

class IceRepresenter : public oops::Application {
 public:
  explicit IceRepresenter(const eckit::mpi::Comm & comm = oops::mpi::world()) : Application(comm) {}

  int execute(const eckit::Configuration & conf) const override {
    const eckit::mpi::Comm & comm = getComm();
    const ijedi::Geometry geom(conf.getSubConfiguration("geometry"), comm);
    const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom);
    const IceDims dims{mom6.nSeaIceCategories(), mom6.nSeaIceLayers(), mom6.nSnowLayers()};
    const StateMapper mapper(dims);

    eckit::LocalConfiguration ic = conf.getSubConfiguration("initial condition");
    if (!ic.has("state variables")) ic.set("state variables", mapper.variableNames());
    ijedi::State xx(geom, ic);
    const Time t0 = parseIso(xx.validTime().toString());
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
    const util::Duration window(conf.getString("window length", "PT24H"));
    const int nsteps = static_cast<int>(window.toSeconds() / tstep);
    const std::string dir = conf.getString("output directory");
    const std::string rk = std::to_string(comm.rank());

    IceState x0(mesh, dims);
    for (const auto & f : work.fields()) {
      atlas::Field d = x0.field(f.name());
      copyField(f, d);
    }

    // the trajectory and the column Jacobians
    auto clock = std::chrono::steady_clock::now();
    auto lap = [&clock]() {
      const auto now = std::chrono::steady_clock::now();
      const double s = std::chrono::duration<double>(now - clock).count();
      clock = now;
      return s;
    };
    IceLinearModel lm(model, LinearModelConfig::fromConfig(conf.getSubConfiguration("linear model")));
    lm.setTrajectory(t0, nsteps);
    const double wTraj = lap();
    const std::vector<std::string> & fields = lm.fields();
    const IceState & xend = work;   // left at the end of the window by setTrajectory

    auto zero = [&](IceState & d) {
      for (const auto & f : fields) atlas::array::make_view<double, 2>(d.field(f)).assign(0.0);
    };
    auto copyInc = [&](const IceState & a, IceState & b) {
      for (const auto & f : fields) {
        atlas::Field d = b.field(f);
        copyField(a.field(f), d);
      }
    };
    auto dot = [&](const IceState & a, const IceState & b) {
      double s = 0.0;
      for (const auto & f : fields) {
        const auto fa = atlas::array::make_view<const double, 2>(a.field(f));
        const auto fb = atlas::array::make_view<const double, 2>(b.field(f));
        for (const idx_t n : owned) {
          for (idx_t l = 0; l < fa.shape(1); ++l) s += fa(n, l) * fb(n, l);
        }
      }
      comm.allReduceInPlace(s, eckit::mpi::sum());
      return s;
    };
    auto norms = [&](const IceState & d) {
      std::ostringstream os;
      os << std::setprecision(3);
      for (const char * f : {"aicen", "vicen", "vsnon", "Tsfcn", "qice", "sice", "qsno"}) {
        const auto v = atlas::array::make_view<const double, 2>(d.field(f));
        double s = 0.0;
        for (const idx_t n : owned) {
          for (idx_t l = 0; l < v.shape(1); ++l) s += v(n, l) * v(n, l);
        }
        comm.allReduceInPlace(s, eckit::mpi::sum());
        os << " " << f << " " << std::sqrt(s);
      }
      return os.str();
    };
    auto gather = [&](const IceState & st) {
      std::vector<double> out;
      for (const auto & fn : fields) {
        const auto v = atlas::array::make_view<const double, 2>(st.field(fn));
        for (idx_t l = 0; l < v.shape(1); ++l) {
          for (const idx_t n : owned) out.push_back(v(n, l));
        }
      }
      return out;
    };
    auto writeDir = [&](const std::string & d) {
      if (comm.rank() == 0) {
        std::filesystem::create_directories(d);
        std::ofstream f(d + "/fields.txt");
        for (const auto & fn : fields) f << fn << " " << x0.field(fn).shape(1) << "\n";
        std::ofstream(d + "/members.txt");
      }
      comm.barrier();
      std::vector<std::int64_t> gi;
      for (const idx_t n : owned) gi.push_back(mesh.globalIndex(n));
      writeRaw(d + "/nodes." + rk + ".i8", gi);
      writeRaw(d + "/x0." + rk + ".f8", gather(x0));
      writeRaw(d + "/xend." + rk + ".f8", gather(xend));
    };

    // dot-product test over the window
    std::vector<double> amp(fields.size(), 1.0);
    for (size_t f = 0; f < fields.size(); ++f) {
      const auto v = atlas::array::make_view<const double, 2>(x0.field(fields[f]));
      double s = 0.0, nn = 0.0;
      for (const idx_t n : owned) {
        for (idx_t l = 0; l < v.shape(1); ++l) {
          if (v(n, l) != 0.0) {
            s += v(n, l) * v(n, l);
            nn += 1.0;
          }
        }
      }
      comm.allReduceInPlace(s, eckit::mpi::sum());
      comm.allReduceInPlace(nn, eckit::mpi::sum());
      amp[f] = nn > 0.0 && s > 0.0 ? 0.01 * std::sqrt(s / nn) : 1.0e-3;
    }
    auto random = [&](IceState & d, std::uint64_t seed, double power) {
      for (size_t f = 0; f < fields.size(); ++f) {
        auto v = atlas::array::make_view<double, 2>(d.field(fields[f]));
        for (const idx_t n : owned) {
          for (idx_t l = 0; l < v.shape(1); ++l) {
            std::mt19937_64 gen(seed * 1000003ULL + static_cast<std::uint64_t>(mesh.globalIndex(n)) * 131ULL
                                + f * 17ULL + l);
            std::normal_distribution<double> nd;
            v(n, l) = mesh.tmask(n) > 0.5 ? std::pow(amp[f], power) * nd(gen) : 0.0;
          }
        }
      }
    };
    double adj = 0.0;
    {
      IceState dx(mesh, dims), dy(mesh, dims), t1(mesh, dims), t2(mesh, dims);
      random(dx, 1, 1.0);
      random(dy, 2, -1.0);
      copyInc(dx, t1);
      lm.forecastTL(t1);
      copyInc(dy, t2);
      lm.forecastAD(t2);
      const double l = dot(t1, dy), r = dot(dx, t2);
      adj = std::abs(l - r) / std::abs(l);
      oops::Log::info() << "ice_representer: adjoint test over the window " << adj << std::endl;
    }
    writeDir(dir);

    // the impulses: a list (impulses), or one (impulse). The cell of an impulse: (i, j), or the
    // Arctic cell (lat > 70) with the largest area of the category at the end of the window
    // among those with a total area of 0.5-0.95 and an ice speed of at least "min speed"
    std::vector<eckit::LocalConfiguration> imps;
    if (conf.has("impulses")) {
      imps = conf.getSubConfigurations("impulses");
    } else {
      imps.push_back(conf.getSubConfiguration("impulse"));
    }
    auto selectCell = [&](const eckit::LocalConfiguration & ip, int cat) {
      const auto a = atlas::array::make_view<const double, 2>(xend.field("aicen"));
      const auto u = atlas::array::make_view<const double, 2>(xend.field("uvel"));
      const auto v = atlas::array::make_view<const double, 2>(xend.field("vvel"));
      const double minSpeed = ip.getDouble("min speed", 0.0);
      // select: area (the largest area of the category) or speed (the fastest ice among the
      // cells whose category area is at least min area)
      const bool bySpeed = ip.getString("select", "area") == "speed";
      const double minArea = ip.getDouble("min area", 0.3);
      double best = -1.0;
      long bestG = -1;
      for (const idx_t n : owned) {
        if (mesh.tmask(n) < 0.5) continue;
        if (ip.has("i") && ip.has("j")) {
          if (mesh.iIndex(n) == ip.getInt("i") && mesh.jIndex(n) == ip.getInt("j")) {
            best = 1.0;
            bestG = mesh.globalIndex(n);
          }
          continue;
        }
        double tot = 0.0;
        for (int k = 0; k < dims.ncat; ++k) tot += a(n, k);
        if (mesh.lat(n) <= 70.0 || tot < 0.5 || tot > 0.95) continue;
        const double speed = std::hypot(u(n, 0), v(n, 0));
        if (speed < minSpeed) continue;
        if (bySpeed && a(n, cat) < minArea) continue;
        const double score = bySpeed ? speed : a(n, cat);
        if (score > best) {
          best = score;
          bestG = mesh.globalIndex(n);
        }
      }
      double gbest = best;
      comm.allReduceInPlace(gbest, eckit::mpi::max());
      long cand = (best == gbest && bestG >= 0) ? bestG : std::numeric_limits<long>::max();
      comm.allReduceInPlace(cand, eckit::mpi::min());
      if (gbest < 0.0 || cand == std::numeric_limits<long>::max()) return -1L;
      return cand;
    };

    bool ok = adj < 1.0e-10;
    {
      const std::string vname = lm.config().columnPhysics;
      for (const auto & ip : imps) {
        const std::string var = ip.getString("variable", "aicen");
        const int cat = ip.getInt("category", 1) - 1;
        const double value = ip.getDouble("value", 1.0);
        const std::string iname = ip.getString("name", "impulse");
        const long gsel = selectCell(ip, cat);
        if (gsel < 0) {
          oops::Log::warning() << "ice_representer: " << iname << ": no cell meets the criteria,"
                               << " skipped" << std::endl;
          ok = false;
          continue;
        }
        double info[5] = {0.0, 0.0, 0.0, 0.0, 0.0};   // lon, lat, i, j, speed (summed over tasks)
        for (const idx_t n : owned) {
          if (mesh.globalIndex(n) != gsel) continue;
          const auto u = atlas::array::make_view<const double, 2>(xend.field("uvel"));
          const auto vv = atlas::array::make_view<const double, 2>(xend.field("vvel"));
          info[0] = mesh.lon(n);
          info[1] = mesh.lat(n);
          info[2] = mesh.iIndex(n);
          info[3] = mesh.jIndex(n);
          info[4] = std::hypot(u(n, 0), vv(n, 0));
          const auto a0 = atlas::array::make_view<const double, 2>(x0.field("aicen"));
          const auto a1 = atlas::array::make_view<const double, 2>(xend.field("aicen"));
          std::cout << "ice_representer: " << iname << " / " << vname << ": cell gidx " << gsel
                    << " (i, j) = (" << info[2] << ", " << info[3] << "), lon " << info[0]
                    << ", lat " << info[1] << ", speed " << info[4] << " m/s\n  aicen t0/tend:";
          for (int k = 0; k < dims.ncat; ++k) std::cout << " " << a0(n, k) << "/" << a1(n, k);
          std::cout << std::endl;
        }
        for (double & x : info) comm.allReduceInPlace(x, eckit::mpi::sum());

        IceState e(mesh, dims), g(mesh, dims), mg(mesh, dims);
        zero(e);
        for (const idx_t n : owned) {
          if (mesh.globalIndex(n) == gsel) {
            atlas::array::make_view<double, 2>(e.field(var))(n, cat) = value;
          }
        }
        copyInc(e, g);
        std::ostringstream jsSteps;
        for (int k = nsteps; k-- > 0;) {
          lm.stepAD(k, g);
          const std::string nm = norms(g);
          oops::Log::info() << "ice_representer: " << iname << " / " << vname
                            << ": after the adjoint of step " << k + 1 << ":" << nm << std::endl;
          jsSteps << (k == nsteps - 1 ? "" : ", ") << "\"" << nm << "\"";
        }
        const double wAD = lap();
        copyInc(g, mg);
        lm.forecastTL(mg);
        const double wTL = lap();
        const double mge = dot(mg, e), gg = dot(g, g);
        oops::Log::info() << "ice_representer: " << iname << " / " << vname << ": <M g, e> = "
                          << mge << ", |g|^2 = " << gg << ", relative difference "
                          << std::abs(mge - gg) / std::abs(gg) << std::endl;
        ok = ok && std::abs(mge - gg) < 1.0e-8 * std::abs(gg) && gg > 0.0;

        const std::string sub = dir + "/" + iname + "_" + vname;
        writeDir(sub);
        writeRaw(sub + "/g." + rk + ".f8", gather(g));
        writeRaw(sub + "/mg." + rk + ".f8", gather(mg));
        if (comm.rank() == 0) {
          std::ofstream js(sub + "/impulse.json");
          js << std::setprecision(10) << "{\"impulse\": \"" << iname << "\", \"fit\": \"" << vname
             << "\", \"variable\": \"" << var << "\", \"category\": " << cat + 1
             << ", \"value\": " << value << ", \"gidx\": " << gsel << ", \"i\": " << info[2]
             << ", \"j\": " << info[3] << ", \"lon\": " << info[0] << ", \"lat\": " << info[1]
             << ", \"speed\": " << info[4] << ", \"steps\": " << nsteps
             << ", \"adjoint test\": " << adj << ", \"Mg.e\": " << mge << ", \"g.g\": " << gg
             << ", \"adjoint norms by step (last first)\": [" << jsSteps.str()
             << "], \"wall\": {\"trajectory\": " << wTraj << ", \"adjoint\": " << wAD
             << ", \"TL\": " << wTL << "}}\n";
        }
      }
    }
    oops::Log::info() << "ice_representer: " << (ok ? "OK" : "FAILED") << std::endl;
    return ok ? 0 : 1;
  }

 private:
  std::string appname() const override { return "icemodel::IceRepresenter"; }
};

}  // namespace icemodel

int main(int argc, char ** argv) {
  oops::Run run(argc, argv);
  icemodel::IceRepresenter app;
  return run.execute(app);
}
