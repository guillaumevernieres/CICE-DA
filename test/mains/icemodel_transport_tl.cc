// icemodel_transport_tl.x config.yaml: tests of the transport TL and adjoint (UpwindTL, TL plan
// phase 3) on the solid-body rotation of icemodel_rotation.x, which crosses the tripole fold.
//
// Two categories (category 1: a blob on a 0.05 background; category 2: a smaller blob, empty
// outside it) with the tracers Tsfcn (on area), qice and sice (on ice volume), qsno (on snow
// volume) and the pond hierarchy alvl (on area), apnd (on alvl), hpnd (on apnd x alvl), which
// exercises the product rule of the conversions. A trajectory of several transport calls
// (dt each, with substeps), then:
//   - dot-product test: |<A dx, dy> - <dx, A' dy>| / |<A dx, dy>| below 1e-12 (dx with the
//     fields' typical amplitudes, dy with their inverses, so that every field counts);
//   - TL against central finite differences of the nonlinear upwind,
//     (U(x + e dx) - U(x - e dx)) / 2e, with dx proportional to the state where a category has ice:
//     the largest error relative to the largest TL value, per field, below 1e-6 (the tracers on
//     the cells where the trajectory category has ice), for the exact derivative (no empty
//     thresholds; the dot-product test covers both);
//   - the sums of squares of A dx per field (random dx seeded by global index), written to the
//     JSON for the comparison between decompositions.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/mpi/Comm.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Application.h"
#include "oops/runs/Run.h"
#include "oops/util/Logger.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"

#include "IceMeshFromGeometry.h"
#include "state/IceState.h"
#include "tangent/UpwindTL.h"

namespace icemodel {

namespace {
constexpr double kDeg = M_PI / 180.0;
std::array<double, 3> xyz(double lonDeg, double latDeg) {
  return {std::cos(latDeg * kDeg) * std::cos(lonDeg * kDeg),
          std::cos(latDeg * kDeg) * std::sin(lonDeg * kDeg), std::sin(latDeg * kDeg)};
}
std::array<double, 3> cross(const std::array<double, 3> & a, const std::array<double, 3> & b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot3(const std::array<double, 3> & a, const std::array<double, 3> & b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
}  // namespace

class TransportTL : public oops::Application {
 public:
  explicit TransportTL(const eckit::mpi::Comm & comm = oops::mpi::world()) : Application(comm) {}

  int execute(const eckit::Configuration & conf) const override {
    const eckit::mpi::Comm & comm = getComm();
    const ijedi::Geometry geom(conf.getSubConfiguration("geometry"), comm);
    const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom);
    const std::unique_ptr<IceMesh> meshPtr = iceMeshFromGeometry(geom);
    const IceMesh & mesh = *meshPtr;
    const IceDims dims{mom6.nSeaIceCategories(), mom6.nSeaIceLayers(), mom6.nSnowLayers()};

    const eckit::LocalConfiguration rc = conf.getSubConfiguration("rotation");
    const double axisLon = rc.getDouble("axis lon");
    const double speed = rc.getDouble("speed");
    const double dt = rc.getDouble("dt", 300.0);
    const int calls = rc.getInt("steps");
    const double blobLon = rc.getDouble("blob lon"), blobLat = rc.getDouble("blob lat");
    const double blobRadius = rc.getDouble("blob radius", 1.5e6);
    const double R = 6371229.0;

    // the trajectory's initial state
    IceState x(mesh, dims);
    {
      const auto c = xyz(blobLon, blobLat);
      auto a = atlas::array::make_view<double, 2>(x.field("aicen"));
      auto v = atlas::array::make_view<double, 2>(x.field("vicen"));
      auto s = atlas::array::make_view<double, 2>(x.field("vsnon"));
      auto si = atlas::array::make_view<double, 2>(x.field("sice"));
      auto qi = atlas::array::make_view<double, 2>(x.field("qice"));
      auto qs = atlas::array::make_view<double, 2>(x.field("qsno"));
      auto ts = atlas::array::make_view<double, 2>(x.field("Tsfcn"));
      auto al = atlas::array::make_view<double, 2>(x.field("alvl"));
      auto ap = atlas::array::make_view<double, 2>(x.field("apnd"));
      auto hp = atlas::array::make_view<double, 2>(x.field("hpnd"));
      for (idx_t n = 0; n < mesh.nNodes(); ++n) {
        if (mesh.tmask(n) < 0.5) continue;
        const double d = R * std::acos(std::max(-1.0, std::min(1.0, dot3(c, xyz(mesh.lon(n), mesh.lat(n))))));
        const double g = std::exp(-(d / blobRadius) * (d / blobRadius));
        const double a1 = 0.05 + 0.8 * g;
        const double a2 = g > 0.3 ? 0.1 * g : 0.0;   // category 2: empty outside the blob
        const double as[2] = {a1, a2};
        for (int k = 0; k < std::min(2, dims.ncat); ++k) {
          if (as[k] == 0.0) continue;
          a(n, k) = as[k];
          v(n, k) = as[k] * (1.0 + k + 0.5 * g);
          s(n, k) = as[k] * (0.1 + 0.05 * g);
          ts(n, k) = -5.0 - 3.0 * g;
          al(n, k) = 0.9 - 0.2 * g;
          ap(n, k) = 0.1 + 0.2 * g;
          hp(n, k) = 0.05 + 0.1 * g;
          for (int l = 0; l < dims.nilyr; ++l) {
            si(n, k * dims.nilyr + l) = 4.0 + g + 0.1 * l;
            qi(n, k * dims.nilyr + l) = -3.0e8 + 2.0e7 * g - 1.0e6 * l;
          }
          for (int l = 0; l < dims.nslyr; ++l) qs(n, k * dims.nslyr + l) = -1.1e8 + 5.0e6 * g;
        }
      }
      const auto axis = xyz(axisLon, rc.getDouble("axis lat", 0.0));
      const double omega = speed / R;
      auto u = atlas::array::make_view<double, 2>(x.field("uvel"));
      auto w = atlas::array::make_view<double, 2>(x.field("vvel"));
      for (idx_t n = 0; n < mesh.nNodes(); ++n) {
        if (!mesh.uCanonical(n) || mesh.umask(n) < 0.5) continue;
        const auto & cells = mesh.uCells(n);
        std::array<std::array<double, 3>, 4> p;
        for (int k = 0; k < 4; ++k) p[k] = xyz(mesh.lon(cells[k].node), mesh.lat(cells[k].node));
        std::array<double, 3> ex, ey, r = xyz(mesh.lonU(n), mesh.latU(n));
        for (int d = 0; d < 3; ++d) {
          ex[d] = (p[1][d] + p[3][d]) - (p[0][d] + p[2][d]);
          ey[d] = (p[2][d] + p[3][d]) - (p[0][d] + p[1][d]);
        }
        const double ex_r = dot3(ex, r);
        for (int d = 0; d < 3; ++d) ex[d] -= ex_r * r[d];
        const double nx = std::sqrt(dot3(ex, ex));
        for (auto & e : ex) e /= nx;
        const auto ey2 = cross(r, ex);
        const double sgn = dot3(ey2, ey) >= 0.0 ? 1.0 : -1.0;
        const auto vel = cross(axis, r);
        u(n, 0) = omega * R * dot3(vel, ex);
        w(n, 0) = omega * R * sgn * dot3(vel, ey2);
      }
      x.haloExchange();
    }

    // the tracers, with the pond hierarchy (Icepack indices in increasing order of dependence)
    std::vector<TracerInfo> tracers;
    int idx = 1;
    auto add = [&](const std::string & f, int nl, int base, std::vector<int> strata) {
      std::vector<int> first;
      for (int k = 0; k < nl; ++k) {
        TracerInfo t;
        t.index = idx++;
        t.field = f;
        t.layer = k;
        t.nlayers = nl;
        t.base = base;
        t.strata = strata;
        tracers.push_back(t);
        first.push_back(t.index);
      }
      return first.front();
    };
    add("Tsfcn", 1, 0, {});
    add("qice", dims.nilyr, 1, {});
    add("qsno", dims.nslyr, 2, {});
    add("sice", dims.nilyr, 1, {});
    const int ialvl = add("alvl", 1, 0, {});
    const int iapnd = add("apnd", 1, 0, {ialvl});
    add("hpnd", 1, 0, {ialvl, iapnd});
    TransportConfig tc;
    tc.maxCourant = rc.getDouble("max courant", 0.9);
    const UpwindTL tlm(mesh, dims, tracers, tc, 1.0e-11);
    // the exact derivative (no empty thresholds beyond the nonlinear model's), for the
    // finite-difference test
    UpwindTL exact(mesh, dims, tracers, tc, 1.0e-11);
    exact.setEmptyThresholds(0.0, 0.0);
    const std::vector<std::string> fields = tlm.fields();

    // the trajectory
    std::vector<UpwindTL::Trajectory> traj;
    IceState x0(mesh, dims);
    copyState(x, x0, mesh);
    int maxSub = 0;
    for (int it = 0; it < calls; ++it) {
      traj.push_back(tlm.linearize(x, dt));
      x.haloExchange();
      maxSub = std::max(maxSub, traj.back().nsub);
    }
    auto A = [&](const IceState & in, IceState & out, const UpwindTL & op) {
      IceState a(mesh, dims), b(mesh, dims);
      copyState(in, a, mesh);
      for (const auto & t : traj) {
        op.tl(t, a, b);
        copyState(b, a, mesh);
      }
      copyState(a, out, mesh);
    };
    auto AT = [&](const IceState & in, IceState & out, const UpwindTL & op) {
      IceState a(mesh, dims), b(mesh, dims);
      copyState(in, a, mesh);
      for (size_t t = traj.size(); t-- > 0;) {
        op.ad(traj[t], a, b);
        copyState(b, a, mesh);
      }
      copyState(a, out, mesh);
    };

    // random increments, seeded by global index (independent of the decomposition)
    const std::map<std::string, double> scale = {
        {"aicen", 0.01}, {"vicen", 0.02}, {"vsnon", 0.002}, {"Tsfcn", 0.3}, {"qice", 1.0e6},
        {"sice", 0.3},   {"qsno", 1.0e6}, {"alvl", 0.02},   {"apnd", 0.02}, {"hpnd", 0.01}};
    // inverse: amplitudes 1 / scale, so that every field weighs the same in <A dx, dy>
    auto random = [&](IceState & d, std::uint64_t seed, bool inverse = false) {
      for (const auto & name : fields) {
        auto f = atlas::array::make_view<double, 2>(d.field(name));
        for (const idx_t n : mesh.ownedNodes()) {
          for (idx_t l = 0; l < f.shape(1); ++l) {
            std::mt19937_64 gen(seed * 1000003ULL + static_cast<std::uint64_t>(mesh.globalIndex(n)) * 131ULL
                                + std::hash<std::string>{}(name) * 7ULL + l);
            std::normal_distribution<double> nd;
            const double amp = inverse ? 1.0 / scale.at(name) : scale.at(name);
            f(n, l) = mesh.tmask(n) > 0.5 ? amp * nd(gen) : 0.0;
          }
        }
      }
    };
    auto dot = [&](const IceState & a, const IceState & b) {
      double s = 0.0;
      for (const auto & name : fields) {
        const auto fa = atlas::array::make_view<const double, 2>(a.field(name));
        const auto fb = atlas::array::make_view<const double, 2>(b.field(name));
        for (const idx_t n : mesh.ownedNodes()) {
          for (idx_t l = 0; l < fa.shape(1); ++l) s += fa(n, l) * fb(n, l);
        }
      }
      comm.allReduceInPlace(s, eckit::mpi::sum());
      return s;
    };

    int failures = 0;
    std::ostringstream js;
    js << std::setprecision(17) << "{\"calls\": " << calls << ", \"max_substeps\": " << maxSub;

    // dot-product test
    IceState dx(mesh, dims), dy(mesh, dims), adx(mesh, dims), aty(mesh, dims);
    random(dx, 1);
    random(dy, 2, true);
    double adj = 0.0;
    for (const UpwindTL * op : {static_cast<const UpwindTL *>(&exact), &tlm}) {
      A(dx, adx, *op);
      AT(dy, aty, *op);
      const double lhs = dot(adx, dy), rhs = dot(dx, aty);
      const double rel = std::abs(lhs - rhs) / std::abs(lhs);
      oops::Log::info() << "transport TL (" << (op == &tlm ? "empty thresholds" : "exact")
                        << "): <A dx, dy> = " << lhs << ", <dx, A' dy> = " << rhs
                        << ", relative difference " << rel << std::endl;
      adj = std::max(adj, rel);
    }
    failures += adj < 1.0e-12 ? 0 : 1;
    js << ", \"adjoint_test\": " << adj;

    // sums of squares of A dx per field
    for (const auto & name : fields) {
      const auto f = atlas::array::make_view<const double, 2>(adx.field(name));
      double s = 0.0;
      for (const idx_t n : mesh.ownedNodes()) {
        for (idx_t l = 0; l < f.shape(1); ++l) s += f(n, l) * f(n, l);
      }
      comm.allReduceInPlace(s, eckit::mpi::sum());
      js << ", \"sumsq_" << name << "\": " << s;
      // the largest |A dx| of the field, and the trajectory's area of its category there
      const auto af = atlas::array::make_view<const double, 2>(x.field("aicen"));
      const int per = f.shape(1) / dims.ncat;
      double big = 0.0, abig = 0.0;
      for (const idx_t n : mesh.ownedNodes()) {
        for (idx_t l = 0; l < f.shape(1); ++l) {
          if (std::abs(f(n, l)) > big) {
            big = std::abs(f(n, l));
            abig = af(n, static_cast<int>(l) / per);
          }
        }
      }
      oops::Log::info() << "transport TL: largest |A dx| of " << name << " " << big
                        << " (category area there " << abig << ")" << std::endl;
    }

    // TL against central finite differences: dx proportional to the state where it has ice
    IceState dp(mesh, dims);
    random(dp, 3);
    {
      const auto a0 = atlas::array::make_view<const double, 2>(x0.field("aicen"));
      for (const auto & name : fields) {
        auto f = atlas::array::make_view<double, 2>(dp.field(name));
        const auto xv = atlas::array::make_view<const double, 2>(x0.field(name));
        const int per = f.shape(1) / dims.ncat;
        for (const idx_t n : mesh.ownedNodes()) {
          for (idx_t l = 0; l < f.shape(1); ++l) {
            const int k = static_cast<int>(l) / per;
            f(n, l) = a0(n, k) > 0.0 ? f(n, l) / scale.at(name) * 0.1 * xv(n, l) : 0.0;
          }
        }
      }
    }
    IceState adp(mesh, dims);
    A(dp, adp, exact);
    const double eps = rc.getDouble("fd epsilon", 1.0e-4);
    auto nonlinear = [&](double e, IceState & out) {
      IceState xs(mesh, dims);
      copyState(x0, xs, mesh, true);
      for (const auto & name : fields) {
        auto f = atlas::array::make_view<double, 2>(xs.field(name));
        const auto d = atlas::array::make_view<const double, 2>(dp.field(name));
        for (const idx_t n : mesh.ownedNodes()) {
          for (idx_t l = 0; l < f.shape(1); ++l) f(n, l) += e * d(n, l);
        }
      }
      xs.haloExchange();
      for (int it = 0; it < calls; ++it) {
        tlm.step(xs, dt);
        xs.haloExchange();
      }
      copyState(xs, out, mesh, true);
    };
    IceState xp(mesh, dims), xm(mesh, dims);
    nonlinear(eps, xp);
    nonlinear(-eps, xm);
    const auto aend = atlas::array::make_view<const double, 2>(x.field("aicen"));
    double worstFd = 0.0;
    for (const auto & name : fields) {
      const auto t = atlas::array::make_view<const double, 2>(adp.field(name));
      const auto p = atlas::array::make_view<const double, 2>(xp.field(name));
      const auto m = atlas::array::make_view<const double, 2>(xm.field(name));
      const int per = t.shape(1) / dims.ncat;
      const bool base = name == "aicen" || name == "vicen" || name == "vsnon";
      double err = 0.0, big = 0.0;
      for (const idx_t n : mesh.ownedNodes()) {
        for (idx_t l = 0; l < t.shape(1); ++l) {
          if (!base && aend(n, static_cast<int>(l) / per) < 1.0e-6) continue;
          const double fd = (p(n, l) - m(n, l)) / (2.0 * eps);
          err = std::max(err, std::abs(fd - t(n, l)));
          big = std::max(big, std::abs(t(n, l)));
        }
      }
      comm.allReduceInPlace(err, eckit::mpi::max());
      comm.allReduceInPlace(big, eckit::mpi::max());
      const double rel = big > 0.0 ? err / big : 0.0;
      worstFd = std::max(worstFd, rel);
      oops::Log::info() << "transport TL against finite differences, " << name << ": max error "
                        << err << " (max TL " << big << ", relative " << rel << ")" << std::endl;
      js << ", \"fd_" << name << "\": " << rel;
    }
    failures += worstFd < 1.0e-6 ? 0 : 1;

    // ---------------------------------------------------------------------------------------
    // Displacement W(x, d) (Upwind::displace) and its TL/AD with respect to x and d, with d the
    // rotation's velocity times `displacement time` (metres at the U points)
    if (conf.has("displacement")) {
      const eckit::LocalConfiguration dc = conf.getSubConfiguration("displacement");
      const double tau = dc.getDouble("displacement time");
      const double ddScale = dc.getDouble("increment scale", 1.0e4);
      atlas::Field du = mesh.createField("du", 1), dv = mesh.createField("dv", 1);
      {
        const auto u = atlas::array::make_view<const double, 2>(x0.field("uvel"));
        const auto w = atlas::array::make_view<const double, 2>(x0.field("vvel"));
        auto a = atlas::array::make_view<double, 2>(du);
        auto b = atlas::array::make_view<double, 2>(dv);
        for (idx_t n = 0; n < mesh.nNodes(); ++n) {
          a(n, 0) = tau * u(n, 0);
          b(n, 0) = tau * w(n, 0);
        }
      }
      const auto canonical = [&](idx_t n) { return mesh.uCanonical(n) && mesh.umask(n) > 0.5; };
      // a random displacement increment on the owned canonical U points
      auto randomD = [&](atlas::Field & f, std::uint64_t seed) {
        auto v = atlas::array::make_view<double, 2>(f);
        v.assign(0.0);
        for (const idx_t n : mesh.ownedNodes()) {
          if (!canonical(n)) continue;
          std::mt19937_64 gen(seed * 1000003ULL
                              + static_cast<std::uint64_t>(mesh.globalIndex(n)) * 131ULL);
          std::normal_distribution<double> nd;
          v(n, 0) = ddScale * nd(gen);
        }
      };
      auto dotD = [&](const atlas::Field & a, const atlas::Field & b) {
        const auto fa = atlas::array::make_view<const double, 2>(a);
        const auto fb = atlas::array::make_view<const double, 2>(b);
        double s = 0.0;
        for (const idx_t n : mesh.ownedNodes()) {
          if (canonical(n)) s += fa(n, 0) * fb(n, 0);
        }
        comm.allReduceInPlace(s, eckit::mpi::sum());
        return s;
      };
      auto sums = [&](const IceState & st, std::map<std::string, double> & out) {
        const auto a = atlas::array::make_view<const double, 2>(st.field("aicen"));
        const auto v = atlas::array::make_view<const double, 2>(st.field("vicen"));
        const auto q = atlas::array::make_view<const double, 2>(st.field("qice"));
        double sa = 0.0, sv = 0.0, se = 0.0;
        for (const idx_t n : mesh.ownedNodes()) {
          for (int k = 0; k < dims.ncat; ++k) {
            sa += a(n, k) * mesh.areaT(n);
            sv += v(n, k) * mesh.areaT(n);
            for (int l = 0; l < dims.nilyr; ++l) {
              se += v(n, k) * q(n, k * dims.nilyr + l) * mesh.areaT(n);
            }
          }
        }
        comm.allReduceInPlace(sa, eckit::mpi::sum());
        comm.allReduceInPlace(sv, eckit::mpi::sum());
        comm.allReduceInPlace(se, eckit::mpi::sum());
        out = {{"area", sa}, {"volume", sv}, {"energy", se}};
      };

      // nonlinear: conservation, bounds, tracers of the receiving cells
      IceState xd(mesh, dims);
      copyState(x0, xd, mesh, true);
      std::map<std::string, double> s0, s1;
      sums(xd, s0);
      const UpwindTL::Displacement dtr = exact.linearizeDisplacement(xd, du, dv);
      xd.haloExchange();
      sums(xd, s1);
      double cons = 0.0;
      for (const auto & kv : s0) {
        cons = std::max(cons, std::abs(s1.at(kv.first) - kv.second) / std::abs(kv.second));
      }
      comm.allReduceInPlace(cons, eckit::mpi::max());
      long received = 0, noTracer = 0, outside = 0, overfull = 0;
      {
        const auto a0 = atlas::array::make_view<const double, 2>(x0.field("aicen"));
        const auto a1 = atlas::array::make_view<const double, 2>(xd.field("aicen"));
        const auto q0 = atlas::array::make_view<const double, 2>(x0.field("qice"));
        const auto q1 = atlas::array::make_view<const double, 2>(xd.field("qice"));
        const auto s0v = atlas::array::make_view<const double, 2>(x0.field("sice"));
        const auto s1v = atlas::array::make_view<const double, 2>(xd.field("sice"));
        // the range of the initial tracers per category (cells with ice)
        std::vector<double> qlo(dims.ncat, 1e300), qhi(dims.ncat, -1e300);
        std::vector<double> slo(dims.ncat, 1e300), shi(dims.ncat, -1e300);
        for (const idx_t n : mesh.ownedNodes()) {
          for (int k = 0; k < dims.ncat; ++k) {
            if (a0(n, k) <= 0.0) continue;
            for (int l = 0; l < dims.nilyr; ++l) {
              qlo[k] = std::min(qlo[k], q0(n, k * dims.nilyr + l));
              qhi[k] = std::max(qhi[k], q0(n, k * dims.nilyr + l));
              slo[k] = std::min(slo[k], s0v(n, k * dims.nilyr + l));
              shi[k] = std::max(shi[k], s0v(n, k * dims.nilyr + l));
            }
          }
        }
        for (int k = 0; k < dims.ncat; ++k) {
          comm.allReduceInPlace(qlo[k], eckit::mpi::min());
          comm.allReduceInPlace(slo[k], eckit::mpi::min());
          comm.allReduceInPlace(qhi[k], eckit::mpi::max());
          comm.allReduceInPlace(shi[k], eckit::mpi::max());
        }
        for (const idx_t n : mesh.ownedNodes()) {
          if (mesh.tmask(n) < 0.5) continue;
          double total = 0.0;
          for (int k = 0; k < dims.ncat; ++k) {
            total += a1(n, k);
            if (a1(n, k) <= 1.0e-6) continue;
            if (a0(n, k) <= 0.0) ++received;
            for (int l = 0; l < dims.nilyr; ++l) {
              const double q = q1(n, k * dims.nilyr + l), sv = s1v(n, k * dims.nilyr + l);
              if (q == 0.0 || sv == 0.0) ++noTracer;
              const double tq = 1.0e-9 * std::abs(qlo[k]), ts = 1.0e-9 * std::abs(shi[k]);
              if (q < qlo[k] - tq || q > qhi[k] + tq || sv < slo[k] - ts || sv > shi[k] + ts) {
                ++outside;
              }
            }
          }
          if (total > 1.0 + 1.0e-12) ++overfull;
        }
        for (long * c : {&received, &noTracer, &outside, &overfull}) {
          comm.allReduceInPlace(*c, eckit::mpi::sum());
        }
      }
      oops::Log::info() << "displacement: " << dtr.nsub << " substeps; relative change of the "
                        << "global area, volume and ice energy " << cons << "; " << received
                        << " categories received ice, " << noTracer
                        << " category layers with ice and a zero tracer, " << outside
                        << " outside the initial tracer range, " << overfull
                        << " cells with total area > 1" << std::endl;
      failures += (cons < 1.0e-12 && noTracer == 0 && outside == 0 && overfull == 0
                   && received > 0) ? 0 : 1;
      js << ", \"disp_substeps\": " << dtr.nsub << ", \"disp_conservation\": " << cons
         << ", \"disp_received\": " << received;

      // the zero displacement's trajectory (one substep, centred faces)
      atlas::Field zu = mesh.createField("zu", 1), zv = mesh.createField("zv", 1);
      atlas::array::make_view<double, 2>(zu).assign(0.0);
      atlas::array::make_view<double, 2>(zv).assign(0.0);
      IceState xz(mesh, dims);
      copyState(x0, xz, mesh, true);
      const UpwindTL::Displacement ztr = exact.linearizeDisplacement(xz, zu, zv);

      // dot-product test of the TL with respect to (x, d), at d and at 0, both operators
      atlas::Field ddu = mesh.createField("ddu", 1), ddv = mesh.createField("ddv", 1);
      atlas::Field bu = mesh.createField("bu", 1), bv = mesh.createField("bv", 1);
      randomD(ddu, 11);
      randomD(ddv, 12);
      double dadj = 0.0;
      for (const UpwindTL::Displacement * tr : {&dtr, &ztr}) {
        for (const UpwindTL * op : {static_cast<const UpwindTL *>(&exact), &tlm}) {
          op->displacementTL(*tr, dx, ddu, ddv, adx);
          op->displacementAD(*tr, dy, aty, bu, bv);
          const double lhs = dot(adx, dy);
          const double rhs = dot(dx, aty) + dotD(ddu, bu) + dotD(ddv, bv);
          const double rel = std::abs(lhs - rhs) / std::abs(lhs);
          oops::Log::info() << "displacement TL (" << (tr == &dtr ? "at d" : "at 0") << ", "
                            << (op == &tlm ? "empty thresholds" : "exact") << "): <W dx, dy> = "
                            << lhs << ", <dx, W' dy> = " << rhs << ", relative difference "
                            << rel << std::endl;
          dadj = std::max(dadj, rel);
        }
      }
      failures += dadj < 1.0e-12 ? 0 : 1;
      js << ", \"disp_adjoint_test\": " << dadj;
      // sums of squares of W dx at d (empty thresholds), for the decompositions
      tlm.displacementTL(dtr, dx, ddu, ddv, adx);
      for (const auto & name : fields) {
        const auto f = atlas::array::make_view<const double, 2>(adx.field(name));
        double sq = 0.0;
        for (const idx_t n : mesh.ownedNodes()) {
          for (idx_t l = 0; l < f.shape(1); ++l) sq += f(n, l) * f(n, l);
        }
        comm.allReduceInPlace(sq, eckit::mpi::sum());
        js << ", \"disp_sumsq_" << name << "\": " << sq;
      }

      // TL against central differences of W in the direction (dp, dd), at d and at 0. The
      // increment of d keeps the sign of d on every U point (dd = d times a factor in
      // [0.5, 1.5]), so that the upwind cells do not change at d; at 0 the centred difference is
      // the mean of the two one-sided derivatives, which is the TL's.
      {
        auto a = atlas::array::make_view<double, 2>(ddu);
        auto b = atlas::array::make_view<double, 2>(ddv);
        const auto u = atlas::array::make_view<const double, 2>(du);
        const auto w = atlas::array::make_view<const double, 2>(dv);
        for (idx_t n = 0; n < mesh.nNodes(); ++n) {
          std::mt19937_64 gen(77ULL + static_cast<std::uint64_t>(mesh.globalIndex(n)) * 131ULL);
          std::uniform_real_distribution<double> ud(0.5, 1.5);
          const double f = ud(gen);
          a(n, 0) = f * u(n, 0);
          b(n, 0) = f * w(n, 0);
        }
      }
      const double deps = dc.getDouble("fd epsilon", 1.0e-4);
      // the largest error of the TL against the centred difference with step e, relative to the
      // largest TL value, over the fields
      auto fdError = [&](const UpwindTL::Displacement & tr, double e) {
        const double s = &tr == &dtr ? 1.0 : 0.0;   // the trajectory's d = s d
        IceState wd(mesh, dims);
        exact.displacementTL(tr, dp, ddu, ddv, wd);
        auto displaced = [&](double ee, IceState & out) {
          IceState xs(mesh, dims);
          copyState(x0, xs, mesh, true);
          for (const auto & name : fields) {
            auto f = atlas::array::make_view<double, 2>(xs.field(name));
            const auto d = atlas::array::make_view<const double, 2>(dp.field(name));
            for (const idx_t n : mesh.ownedNodes()) {
              for (idx_t l = 0; l < f.shape(1); ++l) f(n, l) += ee * d(n, l);
            }
          }
          xs.haloExchange();
          atlas::Field pu = mesh.createField("pu", 1), pv = mesh.createField("pv", 1);
          auto a = atlas::array::make_view<double, 2>(pu);
          auto b = atlas::array::make_view<double, 2>(pv);
          const auto u = atlas::array::make_view<const double, 2>(du);
          const auto w = atlas::array::make_view<const double, 2>(dv);
          const auto iu = atlas::array::make_view<const double, 2>(ddu);
          const auto iw = atlas::array::make_view<const double, 2>(ddv);
          for (idx_t n = 0; n < mesh.nNodes(); ++n) {
            a(n, 0) = s * u(n, 0) + ee * iu(n, 0);
            b(n, 0) = s * w(n, 0) + ee * iw(n, 0);
          }
          exact.displace(xs, pu, pv);
          copyState(xs, out, mesh, true);
        };
        IceState wp(mesh, dims), wm(mesh, dims);
        displaced(e, wp);
        displaced(-e, wm);
        const auto aref = atlas::array::make_view<const double, 2>(
            &tr == &dtr ? xd.field("aicen") : x0.field("aicen"));
        double worst = 0.0;
        for (const auto & name : fields) {
          const auto t = atlas::array::make_view<const double, 2>(wd.field(name));
          const auto p = atlas::array::make_view<const double, 2>(wp.field(name));
          const auto m = atlas::array::make_view<const double, 2>(wm.field(name));
          const int per = t.shape(1) / dims.ncat;
          const bool base = name == "aicen" || name == "vicen" || name == "vsnon";
          double err = 0.0, big = 0.0;
          for (const idx_t n : mesh.ownedNodes()) {
            for (idx_t l = 0; l < t.shape(1); ++l) {
              if (!base && aref(n, static_cast<int>(l) / per) < 1.0e-6) continue;
              const double fd = (p(n, l) - m(n, l)) / (2.0 * e);
              err = std::max(err, std::abs(fd - t(n, l)));
              big = std::max(big, std::abs(t(n, l)));
            }
          }
          comm.allReduceInPlace(err, eckit::mpi::max());
          comm.allReduceInPlace(big, eckit::mpi::max());
          const double rel = big > 0.0 ? err / big : 0.0;
          worst = std::max(worst, rel);
          oops::Log::info() << "displacement TL " << (&tr == &dtr ? "at d" : "at 0")
                            << " against finite differences (step " << e << "), " << name
                            << ": max error " << err << " (max TL " << big << ", relative "
                            << rel << ")" << std::endl;
        }
        return worst;
      };
      // at d: differentiable, the TL is exact
      const double worstD = fdError(dtr, deps);
      failures += worstD < 1.0e-6 ? 0 : 1;
      // at 0 the upwind flux is not differentiable: the centred difference is the mean of the
      // two one-sided derivatives (the TL) only to first order in the step, so its error must
      // shrink with the step
      const double z1 = fdError(ztr, deps), z2 = fdError(ztr, 0.1 * deps);
      failures += (z2 < 1.0e-4 && z2 < 0.2 * z1) ? 0 : 1;
      js << ", \"disp_fd_at_0\": " << z2;
      js << ", \"disp_fd_worst\": " << worstD;
      oops::Log::info() << "displacement: adjoint test " << dadj
                        << ", finite-difference error at d " << worstD << ", at 0 " << z1
                        << " (step " << deps << ") and " << z2 << " (step " << 0.1 * deps << ")"
                        << std::endl;
    }
    js << ", \"fd_worst\": " << worstFd << ", \"failures\": " << failures << "}";
    if (comm.rank() == 0) std::ofstream(conf.getString("json")) << js.str() << std::endl;
    oops::Log::info() << "transport TL: " << calls << " calls, up to " << maxSub
                      << " substeps; adjoint test " << adj << ", worst finite-difference error "
                      << worstFd << (failures ? " FAILED" : " OK") << std::endl;
    return failures ? 1 : 0;
  }

 private:
  /// out = in on the transported fields (all fields with all = true), owned and halo nodes
  static void copyState(const IceState & in, IceState & out, const IceMesh &, bool all = false) {
    for (const auto & f : in.fields()) {
      if (!all && !out.has(f.name())) continue;
      const auto s = atlas::array::make_view<const double, 2>(f);
      auto d = atlas::array::make_view<double, 2>(out.field(f.name()));
      for (idx_t n = 0; n < s.shape(0); ++n) {
        for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
      }
    }
  }
  std::string appname() const override { return "icemodel::TransportTL"; }
};

}  // namespace icemodel

int main(int argc, char ** argv) {
  oops::Run run(argc, argv);
  icemodel::TransportTL app;
  return run.execute(app);
}
