#include "dynamics/MEVP.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "atlas/array.h"

#include "dynamics/StrainRates.h"
#include "util/Timers.h"

namespace icemodel {

// -------------------------------------------------------------------------------------------------
// Can this task compute the stresses of the halo cells around its U points itself? It can when
// every corner U point of those cells that the cell's owner sees is also present here.
bool MEVP::haloCellsComplete(const IceMesh & mesh) const {
  if (haloChecked_) return haloComplete_;
  atlas::Field cnt = mesh.createField("corner_count", 1);
  auto c = atlas::array::make_view<double, 2>(cnt);
  auto count = [&](idx_t n) {
    int k = 0;
    for (int m = 0; m < 4; ++m) k += mesh.corner(n, m).node >= 0 ? 1 : 0;
    return k;
  };
  for (const idx_t n : mesh.ownedNodes()) c(n, 0) = count(n);
  mesh.haloExchange(cnt);
  int ok = 1;
  for (const idx_t n : mesh.ownedNodes()) {
    if (!mesh.uCanonical(n) || mesh.umask(n) < 0.5) continue;
    for (const auto & uc : mesh.uCells(n)) {
      if (uc.node < 0 || mesh.isOwned(uc.node)) continue;
      if (count(uc.node) != static_cast<int>(c(uc.node, 0))) ok = 0;
    }
  }
  mesh.comm().allReduceInPlace(ok, eckit::mpi::min());
  haloComplete_ = ok == 1;
  haloChecked_ = true;
  return haloComplete_;
}

// -------------------------------------------------------------------------------------------------
void MEVP::solve(const IceMesh & mesh, const MomentumProblem & p, IceState & state) const {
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

  // With complete halo cells, the stresses of the halo cells around the owned U points are
  // computed here as well (bit for bit as their owners do): the corner forces need no exchange,
  // only the velocities. Otherwise the corner forces of the owned cells are exchanged.
  const bool local = haloCellsComplete(mesh);

  // T cells whose stresses are computed: wet, with at least one ice U point at a corner, valid
  // metrics; the owned cells, and with `local` the halo cells around the owned ice U points
  std::vector<char> needed(mesh.nNodes(), 0);
  for (const idx_t n : owned) needed[n] = 1;
  std::vector<idx_t> iceU;
  for (const idx_t n : owned) {
    if (mask(n, 0) < 0.5) continue;
    iceU.push_back(n);
    if (local) {
      for (const auto & c : mesh.uCells(n)) {
        if (c.node >= 0) needed[c.node] = 1;
      }
    }
  }
  if (local) {
    // the halo cells start from their owners' stresses
    atlas::FieldSet st;
    for (const auto & name : IceState::stressFields()) st.add(state.field(name));
    mesh.haloExchange(st);
  }
  std::vector<idx_t> cells;
  std::vector<CellKinematics> kin;
  for (idx_t n = 0; n < mesh.nNodes(); ++n) {
    if (!needed[n]) continue;
    bool ice = false;
    for (int k = 0; k < 4; ++k) {
      const auto & r = mesh.corner(n, k);
      ice = ice || (r.node >= 0 && mask(r.node, 0) > 0.5);
    }
    CellKinematics kn(mesh, n);
    if (mesh.tmask(n) > 0.5 && ice && kn.valid()) {
      cells.push_back(n);
      kin.push_back(kn);
    } else {
      for (int k = 0; k < 4; ++k) {
        sp(n, k) = 0.0;
        sm(n, k) = 0.0;
        s12(n, k) = 0.0;
      }
    }
  }
  const idx_t nCells = static_cast<idx_t>(cells.size());
  const idx_t nIceU = static_cast<idx_t>(iceU.size());

  const double ePP = config_.ePlasticPot;
  const double eFactor = config_.eYieldCurve * config_.eYieldCurve / (ePP * ePP * ePP * ePP);
  const double etaFactor = 1.0 / (ePP * ePP);
  const double alphaInv = 1.0 / config_.alpha;
  const double beta = config_.beta;
  const double Ktens = config_.Ktens;
  const double deltaMin = config_.deltaMin;

  // corner forces of the cells (zero for the cells without stresses)
  atlas::Field fcorner = mesh.createField("fcorner", 8);
  auto fc = atlas::array::make_view<double, 2>(fcorner);
  // velocities, both components in one field (one exchange per iteration)
  atlas::Field uvf = mesh.createField("uv", 2);
  auto uv = atlas::array::make_view<double, 2>(uvf);
  {
    auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
    auto v = atlas::array::make_view<double, 2>(state.field("vvel"));
    for (idx_t n = 0; n < mesh.nNodes(); ++n) {
      uv(n, 0) = u(n, 0);
      uv(n, 1) = v(n, 0);
    }
    // U points without ice: at rest
    for (const idx_t n : owned) {
      if (mask(n, 0) < 0.5) {
        uv(n, 0) = 0.0;
        uv(n, 1) = 0.0;
      }
    }
  }
  const auto ucomp = atlas::array::make_view<double, 2>(uvf);

  for (int it = 0; it < config_.mevpIterations; ++it) {
    // 1. stresses at the corners of the cells, and their forces on the corner U points
#pragma omp parallel for schedule(static)
    for (idx_t ic = 0; ic < nCells; ++ic) {
      const idx_t n = cells[ic];
      double uc[4], vc[4], D[4], T[4], S[4];
      for (int k = 0; k < 4; ++k) {
        const IceMesh::URef & r = mesh.corner(n, k);
        if (r.node >= 0) {
          uc[k] = r.sign * ucomp(r.node, 0);
          vc[k] = r.sign * ucomp(r.node, 1);
        } else {
          uc[k] = 0.0;
          vc[k] = 0.0;
        }
      }
      kin[ic].strain(uc, vc, D, T, S);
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
      kin[ic].forces(spk, smk, s12k, fxk, fyk);
      for (int k = 0; k < 4; ++k) {
        fc(n, k) = fxk[k];
        fc(n, 4 + k) = fyk[k];
      }
    }
    if (!local) {
      ScopedTimer st(timers(), "mevp: halo exchange");
      mesh.haloExchange(fcorner);
    }

    // 2. velocities of the owned ice U points
#pragma omp parallel for schedule(static)
    for (idx_t iu = 0; iu < nIceU; ++iu) {
      const idx_t n = iceU[iu];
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
      const double du = uo(n, 0) - uv(n, 0), dv = vo(n, 0) - uv(n, 1);
      const double cw = cwater(n, 0) * std::sqrt(du * du + dv * dv);
      const double tx = cw * (uo(n, 0) * p.cosw - s * vo(n, 0) * p.sinw);
      const double ty = cw * (vo(n, 0) * p.cosw + s * uo(n, 0) * p.sinw);
      const double rx = m / p.dt * (beta * uv(n, 0) + u0(n, 0)) + fix + fx(n, 0) + tx;
      const double ry = m / p.dt * (beta * uv(n, 1) + v0(n, 0)) + fiy + fy(n, 0) + ty;
      double uu, vv;
      solveLocal(cm, cw, fm(n, 0), p.cosw, p.sinw, rx, ry, uu, vv);
      uv(n, 0) = uu;
      uv(n, 1) = vv;
    }
    {
      ScopedTimer st(timers(), "mevp: halo exchange");
      mesh.haloExchange(uvf);
    }
  }

  auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
  auto v = atlas::array::make_view<double, 2>(state.field("vvel"));
  for (idx_t n = 0; n < mesh.nNodes(); ++n) {
    u(n, 0) = uv(n, 0);
    v(n, 0) = uv(n, 1);
  }
}

}  // namespace icemodel
