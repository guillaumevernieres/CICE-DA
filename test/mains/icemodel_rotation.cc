// icemodel_rotation.x config.yaml: transport (upwind or MPDATA) of an ice blob by a solid-body rotation that
// crosses the tripole fold perpendicular to it (M3 test).
//
// The rotation axis lies in the equatorial plane at the longitude of a tripole pole, so the flow
// over the North Pole is perpendicular to the fold. Checks: global conservation (area, ice and
// snow volume, salt), positivity, a tracer of uniform mixing ratio staying uniform, and no seam
// at the fold (the jump between fold neighbours is compared with the jumps between ordinary
// neighbours). Writes a JSON summary and the final aicen/vicen into a copy of a restart (for the
// decomposition comparisons).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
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

#include "CiceRestartWriter.h"
#include "IceMeshFromGeometry.h"
#include "state/IceState.h"
#include "column/IcepackColumns.h"
#include "transport/Mpdata.h"
#include "transport/Upwind.h"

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
double dot(const std::array<double, 3> & a, const std::array<double, 3> & b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
}  // namespace

class Rotation : public oops::Application {
 public:
  explicit Rotation(const eckit::mpi::Comm & comm = oops::mpi::world()) : Application(comm) {}

  int execute(const eckit::Configuration & conf) const override {
    const eckit::mpi::Comm & comm = getComm();
    const ijedi::Geometry geom(conf.getSubConfiguration("geometry"), comm);
    const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom);
    const std::unique_ptr<IceMesh> meshPtr = iceMeshFromGeometry(geom);
    const IceMesh & mesh = *meshPtr;
    const IceDims dims{mom6.nSeaIceCategories(), mom6.nSeaIceLayers(), mom6.nSnowLayers()};
    IceState state(mesh, dims);

    const eckit::LocalConfiguration rc = conf.getSubConfiguration("rotation");
    const double axisLon = rc.getDouble("axis lon");
    const double speed = rc.getDouble("speed");          // m/s at the rotation's equator
    const double dt = rc.getDouble("dt", 300.0);
    const int steps = rc.getInt("steps");
    const double blobLon = rc.getDouble("blob lon"), blobLat = rc.getDouble("blob lat");
    const double blobRadius = rc.getDouble("blob radius", 1.5e6);  // m
    const double R = 6371229.0;

    // initial ice: a blob in category 1 of thickness 1 m, snow 10 cm, salinity 5 everywhere
    const auto c = xyz(blobLon, blobLat);
    auto a = atlas::array::make_view<double, 2>(state.field("aicen"));
    auto v = atlas::array::make_view<double, 2>(state.field("vicen"));
    auto s = atlas::array::make_view<double, 2>(state.field("vsnon"));
    auto si = atlas::array::make_view<double, 2>(state.field("sice"));
    auto qi = atlas::array::make_view<double, 2>(state.field("qice"));
    auto qs = atlas::array::make_view<double, 2>(state.field("qsno"));
    auto ts = atlas::array::make_view<double, 2>(state.field("Tsfcn"));
    for (idx_t n = 0; n < mesh.nNodes(); ++n) {
      if (mesh.tmask(n) < 0.5) continue;
      const double d = R * std::acos(std::max(-1.0, std::min(1.0, dot(c, xyz(mesh.lon(n), mesh.lat(n))))));
      const double ai = 0.05 + 0.85 * std::exp(-(d / blobRadius) * (d / blobRadius));
      a(n, 0) = ai;
      v(n, 0) = ai * 1.0;
      s(n, 0) = ai * 0.1;
      ts(n, 0) = -5.0;
      for (int k = 0; k < dims.nilyr; ++k) {
        si(n, k) = 5.0;
        qi(n, k) = -3.0e8;
      }
      for (int k = 0; k < dims.nslyr; ++k) qs(n, k) = -1.1e8;
    }

    // velocity of the solid-body rotation at the U points, in each U point's grid frame
    const auto axis = xyz(axisLon, rc.getDouble("axis lat", 0.0));
    const double omega = speed / R;
    auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
    auto w = atlas::array::make_view<double, 2>(state.field("vvel"));
    for (idx_t n = 0; n < mesh.nNodes(); ++n) {
      if (!mesh.uCanonical(n) || mesh.umask(n) < 0.5) continue;
      const auto & cells = mesh.uCells(n);  // T(i,j), T(i+1,j), T(i,j+1), T(i+1,j+1)
      std::array<std::array<double, 3>, 4> p;
      for (int k = 0; k < 4; ++k) p[k] = xyz(mesh.lon(cells[k].node), mesh.lat(cells[k].node));
      std::array<double, 3> ex, ey, r = xyz(mesh.lonU(n), mesh.latU(n));
      for (int d = 0; d < 3; ++d) {
        ex[d] = (p[1][d] + p[3][d]) - (p[0][d] + p[2][d]);
        ey[d] = (p[2][d] + p[3][d]) - (p[0][d] + p[1][d]);
      }
      // tangent, orthonormal grid axes
      const double ex_r = dot(ex, r);
      for (int d = 0; d < 3; ++d) ex[d] -= ex_r * r[d];
      const double nx = std::sqrt(dot(ex, ex));
      for (auto & x : ex) x /= nx;
      const auto ey2 = cross(r, ex);
      const double sgn = dot(ey2, ey) >= 0.0 ? 1.0 : -1.0;
      const auto vel = cross(axis, r);  // per unit omega * R
      u(n, 0) = omega * R * dot(vel, ex);
      w(n, 0) = omega * R * sgn * dot(vel, ey2);
    }
    state.haloExchange();

    // transport: the Icepack tracers of a basic configuration, without Icepack
    std::vector<TracerInfo> tracers;
    int idx = 1;
    auto add = [&](const std::string & f, int nl, int base) {
      for (int k = 0; k < nl; ++k) {
        TracerInfo t;
        t.index = idx++;
        t.field = f;
        t.layer = k;
        t.nlayers = nl;
        t.base = base;
        tracers.push_back(t);
      }
    };
    add("Tsfcn", 1, 0);
    add("qice", dims.nilyr, 1);
    add("qsno", dims.nslyr, 2);
    add("sice", dims.nilyr, 1);
    TransportConfig tc;
    tc.maxCourant = rc.getDouble("max courant", 0.9);
    const std::string scheme = rc.getString("scheme", "upwind");
    std::unique_ptr<Transport> transport;
    if (scheme == "mpdata") {
      transport = std::make_unique<Mpdata>(mesh, dims, tracers, tc, 1.0e-11);
    } else {
      transport = std::make_unique<Upwind>(mesh, dims, tracers, tc, 1.0e-11);
    }

    auto totals = [&]() {
      std::vector<double> t(4, 0.0);
      for (const idx_t n : mesh.ownedNodes()) {
        if (mesh.tmask(n) < 0.5) continue;
        const double A = mesh.areaT(n);
        t[0] += a(n, 0) * A;
        t[1] += v(n, 0) * A;
        t[2] += s(n, 0) * A;
        for (int k = 0; k < dims.nilyr; ++k) t[3] += si(n, k) * v(n, 0) / dims.nilyr * A;
      }
      comm.allReduceInPlace(t.begin(), t.end(), eckit::mpi::sum());
      return t;
    };
    const std::vector<double> t0 = totals();
    int maxSub = 0;
    for (int it = 0; it < steps; ++it) maxSub = std::max(maxSub, transport->step(state, dt));
    state.haloExchange();
    const std::vector<double> t1 = totals();

    // accuracy: the exact solution is the initial blob turned by omega t about the axis
    // (Rodrigues), compared on the wet cells away from land (where the rotation, which ignores
    // land, piles the ice up against the coasts)
    const double theta = -omega * dt * steps;
    auto rotate = [&](const std::array<double, 3> & r) {
      const auto kxr = cross(axis, r);
      const double kr = dot(axis, r);
      std::array<double, 3> out;
      for (int d = 0; d < 3; ++d) {
        out[d] = r[d] * std::cos(theta) + kxr[d] * std::sin(theta)
               + axis[d] * kr * (1.0 - std::cos(theta));
      }
      return out;
    };
    double err2 = 0.0, ref2 = 0.0, peak = 0.0, peakExact = 0.0;
    for (const idx_t n : mesh.ownedNodes()) {
      if (mesh.tmask(n) < 0.5) continue;
      const auto r0 = rotate(xyz(mesh.lon(n), mesh.lat(n)));
      const double d = R * std::acos(std::max(-1.0, std::min(1.0, dot(c, r0))));
      const double exact = 0.05 + 0.85 * std::exp(-(d / blobRadius) * (d / blobRadius));
      peak = std::max(peak, a(n, 0));
      peakExact = std::max(peakExact, exact);
      bool open = true;
      for (int dj = -2; dj <= 2 && open; ++dj) {
        for (int di = -2; di <= 2 && open; ++di) {
          const int jj = mesh.jIndex(n) + dj;
          if (jj < 0 || jj >= mesh.grid().nj) continue;
          const idx_t k = mesh.node(mesh.iIndex(n) + di, jj);
          if (k >= 0 && mesh.tmask(k) < 0.5) open = false;
        }
      }
      if (!open) continue;
      err2 += (a(n, 0) - exact) * (a(n, 0) - exact) * mesh.areaT(n);
      ref2 += (exact - 0.05) * (exact - 0.05) * mesh.areaT(n);
    }
    comm.allReduceInPlace(err2, eckit::mpi::sum());
    comm.allReduceInPlace(ref2, eckit::mpi::sum());
    comm.allReduceInPlace(peak, eckit::mpi::max());
    comm.allReduceInPlace(peakExact, eckit::mpi::max());

    // positivity, uniform salinity, seam
    double minA = 1.0, maxSdev = 0.0, foldJump = 0.0, interiorJump = 0.0;
    auto openOcean = [&](idx_t m) {
      for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
          const idx_t k = mesh.nbr(m, di, dj);
          if (k < 0 || mesh.tmask(k) < 0.5) return false;
        }
      }
      return true;
    };
    const int nj = mesh.grid().nj;
    for (const idx_t n : mesh.ownedNodes()) {
      if (mesh.tmask(n) < 0.5) continue;
      minA = std::min(minA, a(n, 0));
      if (v(n, 0) > 1.0e-10) {
        for (int k = 0; k < dims.nilyr; ++k) maxSdev = std::max(maxSdev, std::abs(si(n, k) - 5.0));
      }
      // jumps to the northern neighbour: across the fold on the last row, ordinary elsewhere;
      // away from coasts, where the rotation (which ignores land) piles ice up
      const idx_t north = mesh.nbr(n, 0, 1);
      if (north < 0 || !openOcean(n) || !openOcean(north)) continue;
      const double jump = std::abs(a(n, 0) - a(north, 0));
      if (mesh.jIndex(n) == nj - 1) {
        foldJump = std::max(foldJump, jump);
      } else if (mesh.jIndex(n) >= nj - 4) {
        interiorJump = std::max(interiorJump, jump);
      }
    }
    comm.allReduceInPlace(minA, eckit::mpi::min());
    comm.allReduceInPlace(maxSdev, eckit::mpi::max());
    comm.allReduceInPlace(foldJump, eckit::mpi::max());
    comm.allReduceInPlace(interiorJump, eckit::mpi::max());

    const char * names[4] = {"area", "ice_volume", "snow_volume", "salt"};
    if (comm.rank() == 0) {
      std::ofstream js(conf.getString("json"));
      js << std::setprecision(17) << "{";
      for (int k = 0; k < 4; ++k) {
        js << "\"" << names[k] << "_rel_change\": " << (t1[k] - t0[k]) / t0[k] << ", ";
      }
      js << "\"min_aicen\": " << minA << ", \"max_salinity_deviation\": " << maxSdev
         << ", \"fold_jump\": " << foldJump << ", \"interior_jump\": " << interiorJump
         << ", \"seam_ratio\": " << (interiorJump > 0.0 ? foldJump / interiorJump : 0.0)
         << ", \"max_substeps\": " << maxSub << ", \"peak\": " << peak
         << ", \"peak_exact\": " << peakExact
         << ", \"l2_error\": " << std::sqrt(err2 / ref2) << "}" << std::endl;
    }
    oops::Log::info() << "rotation: area " << (t1[0] - t0[0]) / t0[0] << " volume "
                      << (t1[1] - t0[1]) / t0[1] << " min aicen " << minA << " fold jump "
                      << foldJump << " interior jump " << interiorJump << " peak " << peak
                      << " (exact " << peakExact << ") relative L2 error "
                      << std::sqrt(err2 / ref2) << std::endl;

    // final fields into a copy of the template restart
    const std::string out = conf.getString("output");
    if (comm.rank() == 0) {
      std::filesystem::copy_file(conf.getString("template"), out,
                                 std::filesystem::copy_options::overwrite_existing);
    }
    comm.barrier();
    CiceRestartWriter writer(geom, out);
    CiceRestartWriter::Target ta, tv;
    for (int k = 0; k < dims.ncat; ++k) {
      ta.emplace_back("aicen", k);
      tv.emplace_back("vicen", k);
    }
    writer.add(state.field("aicen"), ta);
    writer.add(state.field("vicen"), tv);
    writer.write();
    return 0;
  }

 private:
  std::string appname() const override { return "icemodel::Rotation"; }
};

}  // namespace icemodel

int main(int argc, char ** argv) {
  oops::Run run(argc, argv);
  icemodel::Rotation app;
  return run.execute(app);
}
