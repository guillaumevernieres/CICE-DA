#include "MEVP.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "atlas/array.h"

#include "StrainRates.h"

namespace icemodel {

void MEVP::solve(const IceMesh & mesh, const MomentumProblem & p, IceState & state) const {
  auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
  auto v = atlas::array::make_view<double, 2>(state.field("vvel"));
  auto sp = atlas::array::make_view<double, 2>(state.field("stressp"));
  auto sm = atlas::array::make_view<double, 2>(state.field("stressm"));
  auto s12 = atlas::array::make_view<double, 2>(state.field("stress12"));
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
  const auto strength = view("strength");

  const auto & owned = mesh.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());

  // T cells whose stresses are computed: wet, with at least one ice U point at a corner
  std::vector<char> active(nOwned, 0);
  std::vector<CellKinematics> kin;
  kin.reserve(nOwned);
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    kin.emplace_back(mesh, n);
    bool ice = false;
    for (int k = 0; k < 4; ++k) {
      const auto & r = mesh.corner(n, k);
      ice = ice || (r.node >= 0 && mask(r.node, 0) > 0.5);
    }
    active[o] = (mesh.tmask(n) > 0.5 && ice && kin.back().valid()) ? 1 : 0;
    if (!active[o]) {
      for (int k = 0; k < 4; ++k) {
        sp(n, k) = 0.0;
        sm(n, k) = 0.0;
        s12(n, k) = 0.0;
      }
    }
  }

  const double ePP = config_.ePlasticPot;
  const double eFactor = config_.eYieldCurve * config_.eYieldCurve / (ePP * ePP * ePP * ePP);
  const double etaFactor = 1.0 / (ePP * ePP);
  const double alphaInv = 1.0 / config_.alpha;
  const double beta = config_.beta;
  const double Ktens = config_.Ktens;
  const double deltaMin = config_.deltaMin;

  atlas::Field fcorner = mesh.createField("fcorner", 8);
  auto fc = atlas::array::make_view<double, 2>(fcorner);
  atlas::FieldSet uv;
  uv.add(state.field("uvel"));
  uv.add(state.field("vvel"));

  for (int it = 0; it < config_.mevpIterations; ++it) {
    // 1. stresses at the corners of the owned T cells, and their forces on the corner U points
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      const idx_t n = owned[o];
      if (!active[o]) {
        for (int k = 0; k < 8; ++k) fc(n, k) = 0.0;
        continue;
      }
      double uc[4], vc[4], D[4], T[4], S[4];
      cornerVelocities(mesh, n, u, v, uc, vc);
      kin[o].strain(uc, vc, D, T, S);
      const double P = strength(n, 0);
      double spk[4], smk[4], s12k[4];
      for (int k = 0; k < 4; ++k) {
        const double delta = std::sqrt(D[k] * D[k] + eFactor * (T[k] * T[k] + S[k] * S[k]));
        const double tmp = P / std::max(delta, deltaMin);  // 2 zeta (capping: Hibler 1979)
        const double zetax2 = (1.0 + Ktens) * tmp;
        const double rep = (1.0 - Ktens) * tmp * delta;    // replacement pressure
        const double etax2 = etaFactor * zetax2;
        sp(n, k) += alphaInv * (zetax2 * D[k] - rep - sp(n, k));
        sm(n, k) += alphaInv * (etax2 * T[k] - sm(n, k));
        s12(n, k) += alphaInv * (0.5 * etax2 * S[k] - s12(n, k));
        spk[k] = sp(n, k);
        smk[k] = sm(n, k);
        s12k[k] = s12(n, k);
      }
      double fxk[4], fyk[4];
      kin[o].forces(spk, smk, s12k, fxk, fyk);
      for (int k = 0; k < 4; ++k) {
        fc(n, k) = fxk[k];
        fc(n, 4 + k) = fyk[k];
      }
    }
    mesh.haloExchange(fcorner);

    // 2. velocities of the owned ice U points
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      const idx_t n = owned[o];
      if (mask(n, 0) < 0.5) {
        u(n, 0) = 0.0;
        v(n, 0) = 0.0;
        continue;
      }
      double fix = 0.0, fiy = 0.0;
      for (const auto & c : mesh.uCells(n)) {
        if (c.node < 0) continue;
        fix += c.sign * fc(c.node, c.corner);
        fiy += c.sign * fc(c.node, 4 + c.corner);
      }
      fix /= mesh.uarea(n);
      fiy /= mesh.uarea(n);
      const double m = mass(n, 0);
      const double cm = (beta + 1.0) * m / p.dt;
      const double s = fm(n, 0) >= 0.0 ? 1.0 : -1.0;
      const double du = uo(n, 0) - u(n, 0), dv = vo(n, 0) - v(n, 0);
      const double cw = cwater(n, 0) * std::sqrt(du * du + dv * dv);
      const double tx = cw * (uo(n, 0) * p.cosw - s * vo(n, 0) * p.sinw);
      const double ty = cw * (vo(n, 0) * p.cosw + s * uo(n, 0) * p.sinw);
      const double rx = m / p.dt * (beta * u(n, 0) + u0(n, 0)) + fix + fx(n, 0) + tx;
      const double ry = m / p.dt * (beta * v(n, 0) + v0(n, 0)) + fiy + fy(n, 0) + ty;
      double uu, vv;
      solveLocal(cm, cw, fm(n, 0), p.cosw, p.sinw, rx, ry, uu, vv);
      u(n, 0) = uu;
      v(n, 0) = vv;
    }
    mesh.haloExchange(uv);
  }
}

}  // namespace icemodel
