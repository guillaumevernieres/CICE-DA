#include "dynamics/Dynamics.h"

#include <algorithm>
#include <cmath>

#include "atlas/array.h"

#include "dynamics/FreeDrift.h"
#include "dynamics/MEVP.h"
#include "dynamics/StrainRates.h"
#include "util/Timers.h"

namespace icemodel {

namespace {
constexpr double kDegToRad = M_PI / 180.0;
}

Dynamics::Dynamics(const IceMesh & mesh, const DynamicsConfig & config,
                   const PhysicalConstants & constants)
    : mesh_(mesh), config_(config), constants_(constants) {
  switch (config_.rheology) {
    case DynamicsConfig::Rheology::freeDrift:
      solver_ = std::make_unique<FreeDrift>(config_.freeDriftIterations);
      break;
    case DynamicsConfig::Rheology::mevp:
      solver_ = std::make_unique<MEVP>(config_);
      break;
    case DynamicsConfig::Rheology::none:
      break;
  }
}

atlas::FieldSet Dynamics::createFields(const IceMesh & mesh) {
  atlas::FieldSet fs;
  for (const char * name : {"aice", "vice", "vsno", "strairxT", "strairyT", "uocn", "vocn",
                            "ss_tltx", "ss_tlty", "strength", "strocnxT", "strocnyT", "divu",
                            "shear", "rdg_conv", "rdg_shear"}) {
    fs.add(mesh.createField(name, 1));
  }
  return fs;
}

// -------------------------------------------------------------------------------------------------
void Dynamics::step(IceState & state, atlas::FieldSet & tFields, double dt) const {
  auto uvel = atlas::array::make_view<double, 2>(state.field("uvel"));
  auto vvel = atlas::array::make_view<double, 2>(state.field("vvel"));
  auto iceumask = atlas::array::make_view<double, 2>(state.field("iceumask"));
  if (!solver_) {
    uvel.assign(0.0);
    vvel.assign(0.0);
    iceumask.assign(0.0);
    deformation(state, tFields);
    return;
  }

  // inputs at T, halos up to date
  {
    atlas::FieldSet in;
    for (const char * name : {"aice", "vice", "vsno", "strairxT", "strairyT", "uocn", "vocn",
                              "ss_tltx", "ss_tlty", "strength"}) {
      in.add(tFields.field(name));
    }
    mesh_.haloExchange(in);
  }
  const auto T = [&](const char * name) {
    return atlas::array::make_view<const double, 2>(tFields.field(name));
  };
  const auto aice = T("aice");
  const auto vice = T("vice");
  const auto vsno = T("vsno");
  const auto strairxT = T("strairxT");
  const auto strairyT = T("strairyT");
  const auto uocnT = T("uocn");
  const auto vocnT = T("vocn");
  const auto tltxT = T("ss_tltx");
  const auto tltyT = T("ss_tlty");

  MomentumProblem prob;
  prob.dt = dt;
  prob.cosw = std::cos(config_.turningAngle * kDegToRad);
  prob.sinw = std::sin(config_.turningAngle * kDegToRad);
  for (const char * name : {"umass", "aiu", "iceMask", "forcex", "forcey", "uocn", "vocn",
                            "cwater", "fm", "uinit", "vinit"}) {
    prob.fields.add(mesh_.createField(name, 1));
  }
  prob.fields.add(tFields.field("strength"));
  const auto P = [&](const char * name) {
    return atlas::array::make_view<double, 2>(prob.fields.field(name));
  };
  auto umass = P("umass");
  auto aiu = P("aiu");
  auto mask = P("iceMask");
  auto forcex = P("forcex");
  auto forcey = P("forcey");
  auto uocn = P("uocn");
  auto vocn = P("vocn");
  auto cwater = P("cwater");
  auto fm = P("fm");
  auto uinit = P("uinit");
  auto vinit = P("vinit");

  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  const double rhoi = constants_.rhoi, rhos = constants_.rhos;

  // U-point quantities: area-weighted means of the four T cells (vectors turned across the fold)
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    const bool wasIce = iceumask(n, 0) > 0.5;
    mask(n, 0) = 0.0;
    if (mesh_.umask(n) < 0.5) {
      uvel(n, 0) = 0.0;
      vvel(n, 0) = 0.0;
      iceumask(n, 0) = 0.0;
      continue;
    }
    double w = 0.0, a = 0.0, m = 0.0, sx = 0.0, sy = 0.0, ox = 0.0, oy = 0.0, tx = 0.0, ty = 0.0;
    for (const auto & c : mesh_.uCells(n)) {
      const double wc = mesh_.areaT(c.node);
      w += wc;
      a += wc * aice(c.node, 0);
      m += wc * (rhoi * vice(c.node, 0) + rhos * vsno(c.node, 0));
      sx += wc * c.sign * strairxT(c.node, 0);
      sy += wc * c.sign * strairyT(c.node, 0);
      ox += wc * c.sign * uocnT(c.node, 0);
      oy += wc * c.sign * vocnT(c.node, 0);
      tx += wc * c.sign * tltxT(c.node, 0);
      ty += wc * c.sign * tltyT(c.node, 0);
    }
    aiu(n, 0) = a / w;
    umass(n, 0) = m / w;
    uocn(n, 0) = ox / w;
    vocn(n, 0) = oy / w;
    fm(n, 0) = mesh_.fcorU(n) * umass(n, 0);
    cwater(n, 0) = constants_.rhow * constants_.dragio * aiu(n, 0);
    double tiltx = 0.0, tilty = 0.0;
    if (config_.tilt == "geostrophic") {
      tiltx = -fm(n, 0) * vocn(n, 0);
      tilty = fm(n, 0) * uocn(n, 0);
    } else if (config_.tilt == "forcing") {
      tiltx = -constants_.gravit * umass(n, 0) * tx / w;
      tilty = -constants_.gravit * umass(n, 0) * ty / w;
    }
    forcex(n, 0) = sx / w + tiltx;
    forcey(n, 0) = sy / w + tilty;
    const bool ice = aiu(n, 0) > config_.dynAreaMin && umass(n, 0) > config_.dynMassMin;
    mask(n, 0) = ice ? 1.0 : 0.0;
    iceumask(n, 0) = mask(n, 0);
    if (ice && !wasIce) {
      // new ice point: start from the ocean velocity (CICE dyn_prep2)
      uvel(n, 0) = uocn(n, 0);
      vvel(n, 0) = vocn(n, 0);
    } else if (!ice) {
      uvel(n, 0) = 0.0;
      vvel(n, 0) = 0.0;
    }
    uinit(n, 0) = uvel(n, 0);
    vinit(n, 0) = vvel(n, 0);
  }
  {
    atlas::FieldSet ex;
    ex.add(prob.fields.field("iceMask"));
    ex.add(prob.fields.field("aiu"));
    ex.add(state.field("uvel"));
    ex.add(state.field("vvel"));
    ex.add(state.field("iceumask"));
    mesh_.haloExchange(ex);
  }

  {
    ScopedTimer st(timers(), "dynamics: solver");
    solver_->solve(mesh_, prob, state);
  }

  // ice-ocean stress at U (CICE dyn_finish), then per unit ice area at T for Icepack
  atlas::Field taux = mesh_.createField("taux", 1);
  atlas::Field tauy = mesh_.createField("tauy", 1);
  auto tx = atlas::array::make_view<double, 2>(taux);
  auto ty = atlas::array::make_view<double, 2>(tauy);
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mask(n, 0) < 0.5 || aiu(n, 0) <= 0.0) continue;
    const double s = fm(n, 0) >= 0.0 ? 1.0 : -1.0;
    const double du = uocn(n, 0) - uvel(n, 0), dv = vocn(n, 0) - vvel(n, 0);
    const double cw = cwater(n, 0) * std::sqrt(du * du + dv * dv);
    // per unit ice area
    tx(n, 0) = cw * (du * prob.cosw - s * dv * prob.sinw) / aiu(n, 0);
    ty(n, 0) = cw * (dv * prob.cosw + s * du * prob.sinw) / aiu(n, 0);
  }
  atlas::FieldSet tau;
  tau.add(taux);
  tau.add(tauy);
  mesh_.haloExchange(tau);
  auto strocnxT = atlas::array::make_view<double, 2>(tFields.field("strocnxT"));
  auto strocnyT = atlas::array::make_view<double, 2>(tFields.field("strocnyT"));
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    double sx = 0.0, sy = 0.0;
    for (int k = 0; k < 4; ++k) {
      const auto & r = mesh_.corner(n, k);
      if (r.node < 0) continue;
      sx += r.sign * tx(r.node, 0);
      sy += r.sign * ty(r.node, 0);
    }
    strocnxT(n, 0) = 0.25 * sx;
    strocnyT(n, 0) = 0.25 * sy;
  }

  deformation(state, tFields);
}

// -------------------------------------------------------------------------------------------------
void Dynamics::deformation(const IceState & state, atlas::FieldSet & tFields) const {
  const auto u = atlas::array::make_view<double, 2>(
      const_cast<atlas::Field &>(state.field("uvel")));
  const auto v = atlas::array::make_view<double, 2>(
      const_cast<atlas::Field &>(state.field("vvel")));
  auto divu = atlas::array::make_view<double, 2>(tFields.field("divu"));
  auto shear = atlas::array::make_view<double, 2>(tFields.field("shear"));
  auto conv = atlas::array::make_view<double, 2>(tFields.field("rdg_conv"));
  auto rshear = atlas::array::make_view<double, 2>(tFields.field("rdg_shear"));
  const double ePP = config_.ePlasticPot;
  const double eFactor = config_.eYieldCurve * config_.eYieldCurve / (ePP * ePP * ePP * ePP);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    divu(n, 0) = 0.0;
    shear(n, 0) = 0.0;
    conv(n, 0) = 0.0;
    rshear(n, 0) = 0.0;
    if (mesh_.tmask(n) < 0.5) continue;
    const CellKinematics kin(mesh_, n);
    if (!kin.valid()) continue;
    double uc[4], vc[4], D[4], T[4], S[4];
    cornerVelocities(mesh_, n, u, v, uc, vc);
    kin.strain(uc, vc, D, T, S);
    double dm = 0.0, tm = 0.0, sm = 0.0, delta = 0.0;
    for (int k = 0; k < 4; ++k) {
      dm += 0.25 * D[k];
      tm += 0.25 * T[k];
      sm += 0.25 * S[k];
      delta += 0.25 * std::sqrt(D[k] * D[k] + eFactor * (T[k] * T[k] + S[k] * S[k]));
    }
    divu(n, 0) = dm;
    shear(n, 0) = std::sqrt(tm * tm + sm * sm);
    // Icepack ridging rates (CICE deformations)
    conv(n, 0) = -std::min(dm, 0.0);
    rshear(n, 0) = 0.5 * (delta - std::abs(dm));
  }
}

}  // namespace icemodel
