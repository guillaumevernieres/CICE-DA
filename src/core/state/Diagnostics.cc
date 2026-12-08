#include "state/Diagnostics.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

#include "atlas/array.h"
#include "eckit/mpi/Comm.h"

namespace icemodel {

Budget computeBudget(const IceState & state, double rhoi, double rhos) {
  const IceMesh & mesh = state.mesh();
  const IceDims & d = state.dims();
  const auto a = atlas::array::make_view<const double, 2>(state.field("aicen"));
  const auto v = atlas::array::make_view<const double, 2>(state.field("vicen"));
  const auto s = atlas::array::make_view<const double, 2>(state.field("vsnon"));
  const auto qi = atlas::array::make_view<const double, 2>(state.field("qice"));
  const auto si = atlas::array::make_view<const double, 2>(state.field("sice"));
  const auto qs = atlas::array::make_view<const double, 2>(state.field("qsno"));
  const auto u = atlas::array::make_view<const double, 2>(state.field("uvel"));
  const auto w = atlas::array::make_view<const double, 2>(state.field("vvel"));

  std::vector<double> sums(7, 0.0);
  std::vector<double> mins(3, std::numeric_limits<double>::max());
  std::vector<double> maxs(2, 0.0);
  for (const idx_t n : mesh.ownedNodes()) {
    if (mesh.tmask(n) < 0.5) continue;
    const double A = mesh.areaT(n);
    double aice = 0.0;
    for (int k = 0; k < d.ncat; ++k) {
      aice += a(n, k);
      sums[0] += a(n, k) * A;
      sums[1] += v(n, k) * A;
      sums[2] += s(n, k) * A;
      for (int l = 0; l < d.nilyr; ++l) {
        sums[5] += si(n, k * d.nilyr + l) * v(n, k) / d.nilyr * A;
        sums[6] += qi(n, k * d.nilyr + l) * v(n, k) / d.nilyr * A;
      }
      for (int l = 0; l < d.nslyr; ++l) sums[6] += qs(n, k * d.nslyr + l) * s(n, k) / d.nslyr * A;
      mins[0] = std::min(mins[0], a(n, k));
      mins[1] = std::min(mins[1], v(n, k));
      mins[2] = std::min(mins[2], s(n, k));
    }
    maxs[0] = std::max(maxs[0], aice);
    if (mesh.umask(n) > 0.5) {
      maxs[1] = std::max(maxs[1], std::sqrt(u(n, 0) * u(n, 0) + w(n, 0) * w(n, 0)));
    }
  }
  const auto & comm = mesh.comm();
  comm.allReduceInPlace(sums.begin(), sums.end(), eckit::mpi::sum());
  comm.allReduceInPlace(mins.begin(), mins.end(), eckit::mpi::min());
  comm.allReduceInPlace(maxs.begin(), maxs.end(), eckit::mpi::max());
  Budget b;
  b.area = sums[0];
  b.iceVolume = sums[1];
  b.snowVolume = sums[2];
  b.iceMass = rhoi * sums[1];
  b.snowMass = rhos * sums[2];
  b.salt = rhoi * sums[5] * 1.0e-3;
  b.enthalpy = sums[6];
  b.minAicen = mins[0];
  b.minVicen = mins[1];
  b.minVsnon = mins[2];
  b.maxAice = maxs[0];
  b.maxSpeed = maxs[1];
  return b;
}

std::string Budget::str() const {
  std::ostringstream os;
  os << std::setprecision(16) << "area " << area << " m2, ice volume " << iceVolume
     << " m3, snow volume " << snowVolume << " m3, salt " << salt << " kg, enthalpy "
     << enthalpy << " J; min aicen " << minAicen << " vicen " << minVicen << " vsnon "
     << minVsnon << "; max aice " << maxAice << ", max speed " << maxSpeed << " m/s";
  return os.str();
}

}  // namespace icemodel
