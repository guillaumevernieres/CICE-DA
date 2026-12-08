#include "transport/Displacement.h"

#include <cmath>

#include "atlas/array.h"

namespace icemodel {

namespace {
constexpr double kDeg = M_PI / 180.0;
using V3 = std::array<double, 3>;
V3 xyz(double lonDeg, double latDeg) {
  return {std::cos(latDeg * kDeg) * std::cos(lonDeg * kDeg),
          std::cos(latDeg * kDeg) * std::sin(lonDeg * kDeg), std::sin(latDeg * kDeg)};
}
double dot3(const V3 & a, const V3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
/// The unit vector of a, without its component along the unit vector r
V3 tangent(V3 a, const V3 & r) {
  const double ar = dot3(a, r);
  for (int d = 0; d < 3; ++d) a[d] -= ar * r[d];
  const double na = std::sqrt(dot3(a, a));
  for (auto & x : a) x /= na;
  return a;
}
}  // namespace

DisplacementMap::DisplacementMap(const IceMesh & mesh) : mesh_(mesh) {
  proj_.assign(mesh_.nNodes(), {0.0, 0.0, 0.0, 0.0});
  for (idx_t n = 0; n < mesh_.nNodes(); ++n) {
    if (!mesh_.uCanonical(n) || mesh_.umask(n) < 0.5) continue;
    const auto & cells = mesh_.uCells(n);
    bool ok = true;
    for (const auto & c : cells) ok = ok && c.node >= 0;
    if (!ok) continue;
    // the cells around U(i, j): T(i, j), T(i + 1, j), T(i, j + 1), T(i + 1, j + 1)
    std::array<V3, 4> p;
    for (int k = 0; k < 4; ++k) p[k] = xyz(mesh_.lon(cells[k].node), mesh_.lat(cells[k].node));
    const V3 r = xyz(mesh_.lonU(n), mesh_.latU(n));
    V3 ex, ey;
    for (int d = 0; d < 3; ++d) {
      ex[d] = (p[1][d] + p[3][d]) - (p[0][d] + p[2][d]);
      ey[d] = (p[2][d] + p[3][d]) - (p[0][d] + p[1][d]);
    }
    ex = tangent(ex, r);
    ey = tangent(ey, r);
    const double lon = mesh_.lonU(n) * kDeg, lat = mesh_.latU(n) * kDeg;
    const V3 east = {-std::sin(lon), std::cos(lon), 0.0};
    const V3 north = {-std::sin(lat) * std::cos(lon), -std::sin(lat) * std::sin(lon),
                      std::cos(lat)};
    proj_[n] = {dot3(ex, east), dot3(ex, north), dot3(ey, east), dot3(ey, north)};
  }
}

void DisplacementMap::toU(const atlas::Field & de, const atlas::Field & dn, atlas::Field & du,
                          atlas::Field & dv) const {
  atlas::Field e = mesh_.createField("de", 1), w = mesh_.createField("dn", 1);
  {
    const auto se = atlas::array::make_view<const double, 2>(de);
    const auto sn = atlas::array::make_view<const double, 2>(dn);
    auto te = atlas::array::make_view<double, 2>(e);
    auto tn = atlas::array::make_view<double, 2>(w);
    te.assign(0.0);
    tn.assign(0.0);
    for (const idx_t n : mesh_.ownedNodes()) {
      te(n, 0) = se(n, 0);
      tn(n, 0) = sn(n, 0);
    }
  }
  mesh_.haloExchange(e);
  mesh_.haloExchange(w);
  const auto te = atlas::array::make_view<const double, 2>(e);
  const auto tn = atlas::array::make_view<const double, 2>(w);
  auto u = atlas::array::make_view<double, 2>(du);
  auto v = atlas::array::make_view<double, 2>(dv);
  u.assign(0.0);
  v.assign(0.0);
  for (const idx_t n : mesh_.ownedNodes()) {
    const auto & pr = proj_[n];
    if (pr[0] == 0.0 && pr[1] == 0.0 && pr[2] == 0.0 && pr[3] == 0.0) continue;
    double me = 0.0, mn = 0.0;
    for (const auto & c : mesh_.uCells(n)) {
      me += 0.25 * te(c.node, 0);
      mn += 0.25 * tn(c.node, 0);
    }
    u(n, 0) = pr[0] * me + pr[1] * mn;
    v(n, 0) = pr[2] * me + pr[3] * mn;
  }
  mesh_.haloExchange(du);
  mesh_.haloExchange(dv);
}

void DisplacementMap::toUAD(const atlas::Field & du, const atlas::Field & dv, atlas::Field & de,
                            atlas::Field & dn) const {
  // the transpose of the final halo exchange of toU, on copies
  atlas::Field cu = mesh_.createField("du", 1), cv = mesh_.createField("dv", 1);
  {
    const auto su = atlas::array::make_view<const double, 2>(du);
    const auto sv = atlas::array::make_view<const double, 2>(dv);
    auto tu = atlas::array::make_view<double, 2>(cu);
    auto tv = atlas::array::make_view<double, 2>(cv);
    for (idx_t n = 0; n < su.shape(0); ++n) {
      tu(n, 0) = su(n, 0);
      tv(n, 0) = sv(n, 0);
    }
  }
  mesh_.adjointHaloExchange(cu);
  mesh_.adjointHaloExchange(cv);
  const auto u = atlas::array::make_view<const double, 2>(cu);
  const auto v = atlas::array::make_view<const double, 2>(cv);
  auto e = atlas::array::make_view<double, 2>(de);
  auto w = atlas::array::make_view<double, 2>(dn);
  e.assign(0.0);
  w.assign(0.0);
  // serial: U points share their cells
  for (const idx_t n : mesh_.ownedNodes()) {
    const auto & pr = proj_[n];
    if (pr[0] == 0.0 && pr[1] == 0.0 && pr[2] == 0.0 && pr[3] == 0.0) continue;
    const double me = pr[0] * u(n, 0) + pr[2] * v(n, 0);
    const double mn = pr[1] * u(n, 0) + pr[3] * v(n, 0);
    for (const auto & c : mesh_.uCells(n)) {
      e(c.node, 0) += 0.25 * me;
      w(c.node, 0) += 0.25 * mn;
    }
  }
  mesh_.adjointHaloExchange(de);
  mesh_.adjointHaloExchange(dn);
}

}  // namespace icemodel
