#include "dynamics/FreeDrift.h"

#include <cmath>

#include "atlas/array.h"

namespace icemodel {

void FreeDrift::solve(const IceMesh & mesh, const MomentumProblem & p, IceState & state) const {
  auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
  auto v = atlas::array::make_view<double, 2>(state.field("vvel"));
  const auto view = [&](const char * name) {
    return atlas::array::make_view<const double, 2>(p.fields.field(name));
  };
  const auto mass = view("umass");
  const auto mask = view("iceMask");
  const auto fx = view("forcex");
  const auto fy = view("forcey");
  const auto uo = view("uocn");
  const auto vo = view("vocn");
  const auto cwater = view("cwater");
  const auto fm = view("fm");
  const auto u0 = view("uinit");
  const auto v0 = view("vinit");
  const auto & owned = mesh.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());

#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mask(n, 0) < 0.5) {
      u(n, 0) = 0.0;
      v(n, 0) = 0.0;
      continue;
    }
    const double cm = mass(n, 0) / p.dt;
    const double s = fm(n, 0) >= 0.0 ? 1.0 : -1.0;
    double uu = u0(n, 0), vv = v0(n, 0);
    for (int it = 0; it < iterations_; ++it) {
      const double du = uo(n, 0) - uu, dv = vo(n, 0) - vv;
      const double cw = cwater(n, 0) * std::sqrt(du * du + dv * dv);
      const double tx = cw * (uo(n, 0) * p.cosw - s * vo(n, 0) * p.sinw);
      const double ty = cw * (vo(n, 0) * p.cosw + s * uo(n, 0) * p.sinw);
      const double rx = cm * u0(n, 0) + fx(n, 0) + tx;
      const double ry = cm * v0(n, 0) + fy(n, 0) + ty;
      solveLocal(cm, cw, fm(n, 0), p.cosw, p.sinw, rx, ry, uu, vv);
    }
    u(n, 0) = uu;
    v(n, 0) = vv;
  }
  atlas::FieldSet uv;
  uv.add(state.field("uvel"));
  uv.add(state.field("vvel"));
  mesh.haloExchange(uv);
}

}  // namespace icemodel
