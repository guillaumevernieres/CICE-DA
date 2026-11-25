#include "Upwind.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "atlas/array.h"
#include "eckit/mpi/Comm.h"

#include "StrainRates.h"

namespace icemodel {

Upwind::Upwind(const IceMesh & mesh, const IceDims & dims, const std::vector<TracerInfo> & tr,
               const TransportConfig & config, double puny)
    : mesh_(mesh), dims_(dims), tracers_(tr), config_(config), puny_(puny) {
  // strata before the tracers carried on them
  std::sort(tracers_.begin(), tracers_.end(),
            [](const TracerInfo & a, const TracerInfo & b) { return a.index < b.index; });
  nq_ = dims_.ncat * (3 + static_cast<int>(tracers_.size()));
}

// -------------------------------------------------------------------------------------------------
void Upwind::toConserved(const IceState & state, atlas::Field & qf) const {
  auto q = atlas::array::make_view<double, 2>(qf);
  const auto a = atlas::array::make_view<const double, 2>(state.field("aicen"));
  const auto v = atlas::array::make_view<const double, 2>(state.field("vicen"));
  const auto s = atlas::array::make_view<const double, 2>(state.field("vsnon"));
  std::vector<atlas::array::ArrayView<const double, 2>> tv;
  std::map<int, size_t> byIndex;
  for (size_t t = 0; t < tracers_.size(); ++t) {
    tv.push_back(atlas::array::make_view<const double, 2>(state.field(tracers_[t].field)));
    byIndex[tracers_[t].index] = t;
  }
  const int ntr = static_cast<int>(tracers_.size());
  const idx_t nn = mesh_.nNodes();
#pragma omp parallel for schedule(static)
  for (idx_t n = 0; n < nn; ++n) {
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * (3 + ntr);
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      q(n, off + 0) = base[0];
      q(n, off + 1) = base[1];
      q(n, off + 2) = base[2];
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        double w = base[ti.base];
        for (const int st : ti.strata) {
          const TracerInfo & ts = tracers_[byIndex.at(st)];
          w *= tv[byIndex.at(st)](n, k * ts.nlayers + ts.layer);
        }
        q(n, off + 3 + t) = tv[t](n, k * ti.nlayers + ti.layer) * w;
      }
    }
  }
}

void Upwind::fromConserved(const atlas::Field & qf, IceState & state) const {
  const auto q = atlas::array::make_view<const double, 2>(qf);
  auto a = atlas::array::make_view<double, 2>(state.field("aicen"));
  auto v = atlas::array::make_view<double, 2>(state.field("vicen"));
  auto s = atlas::array::make_view<double, 2>(state.field("vsnon"));
  std::vector<atlas::array::ArrayView<double, 2>> tv;
  std::map<int, size_t> byIndex;
  for (size_t t = 0; t < tracers_.size(); ++t) {
    tv.push_back(atlas::array::make_view<double, 2>(state.field(tracers_[t].field)));
    byIndex[tracers_[t].index] = t;
  }
  const int ntr = static_cast<int>(tracers_.size());
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) continue;
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * (3 + ntr);
      // tiny negative round-off of the upwind update
      a(n, k) = std::max(0.0, q(n, off + 0));
      v(n, k) = std::max(0.0, q(n, off + 1));
      s(n, k) = std::max(0.0, q(n, off + 2));
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        double w = base[ti.base];
        for (const int st : ti.strata) {
          const TracerInfo & ts = tracers_[byIndex.at(st)];
          w *= tv[byIndex.at(st)](n, k * ts.nlayers + ts.layer);
        }
        // empty category: tracers are zero, except the surface temperature which keeps its
        // value (Icepack resets empty categories in its clean-up)
        if (w > puny_ * puny_) {
          tv[t](n, k * ti.nlayers + ti.layer) = q(n, off + 3 + t) / w;
        } else if (ti.field != "Tsfcn") {
          tv[t](n, k * ti.nlayers + ti.layer) = 0.0;
        }
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------
int Upwind::step(IceState & state, double dt) const {
  const auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
  const auto v = atlas::array::make_view<double, 2>(state.field("vvel"));
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  using C = IceMesh::Corner;

  // Face transport coefficients (m^2/s) of every owned cell, positive eastward / northward:
  // east, west, north, south; zero for a face with a land or absent neighbour.
  std::vector<std::array<double, 4>> cf(nOwned);
  std::vector<std::array<idx_t, 4>> nb(nOwned);
  double maxFrac = 0.0;
#pragma omp parallel for schedule(static) reduction(max : maxFrac)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    double uc[4], vc[4];
    cornerVelocities(mesh_, n, u, v, uc, vc);
    nb[o] = {mesh_.nbr(n, 1, 0), mesh_.nbr(n, -1, 0), mesh_.nbr(n, 0, 1), mesh_.nbr(n, 0, -1)};
    cf[o] = {0.5 * (uc[C::NE] + uc[C::SE]) * mesh_.HTE(n),
             0.5 * (uc[C::NW] + uc[C::SW]) * mesh_.HTW(n),
             0.5 * (vc[C::NW] + vc[C::NE]) * mesh_.HTN(n),
             0.5 * (vc[C::SW] + vc[C::SE]) * mesh_.HTS(n)};
    for (int f = 0; f < 4; ++f) {
      if (mesh_.tmask(n) < 0.5 || nb[o][f] < 0 || mesh_.tmask(nb[o][f]) < 0.5) cf[o][f] = 0.0;
    }
    if (mesh_.tmask(n) > 0.5 && mesh_.areaT(n) > 0.0) {
      const double out = std::max(cf[o][0], 0.0) + std::max(-cf[o][1], 0.0)
                       + std::max(cf[o][2], 0.0) + std::max(-cf[o][3], 0.0);
      maxFrac = std::max(maxFrac, out * dt / mesh_.areaT(n));
    }
  }
  mesh_.comm().allReduceInPlace(maxFrac, eckit::mpi::max());
  const int nsub = std::max(1, static_cast<int>(std::ceil(maxFrac / config_.maxCourant)));
  if (maxFrac == 0.0) return 0;
  const double dts = dt / nsub;

  atlas::Field qf = mesh_.createField("conserved", nq_);
  toConserved(state, qf);
  auto q = atlas::array::make_view<double, 2>(qf);
  std::vector<double> dq(static_cast<size_t>(nOwned) * nq_);

  for (int sub = 0; sub < nsub; ++sub) {
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      const idx_t n = owned[o];
      double * d = &dq[static_cast<size_t>(o) * nq_];
      for (int l = 0; l < nq_; ++l) d[l] = 0.0;
      if (mesh_.tmask(n) < 0.5) continue;
      const auto & c = cf[o];
      const auto & m = nb[o];
      // outflow is positive: east and north faces leave with positive c, west and south with
      // negative c
      const idx_t up[4] = {c[0] > 0.0 ? n : m[0], c[1] > 0.0 ? m[1] : n,
                           c[2] > 0.0 ? n : m[2], c[3] > 0.0 ? m[3] : n};
      const double sgn[4] = {1.0, -1.0, 1.0, -1.0};
      const double scale = dts / mesh_.areaT(n);
      for (int f = 0; f < 4; ++f) {
        if (c[f] == 0.0) continue;
        const double w = sgn[f] * c[f] * scale;
        for (int l = 0; l < nq_; ++l) d[l] -= w * q(up[f], l);
      }
    }
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      const idx_t n = owned[o];
      const double * d = &dq[static_cast<size_t>(o) * nq_];
      for (int l = 0; l < nq_; ++l) q(n, l) += d[l];
    }
    mesh_.haloExchange(qf);
  }

  fromConserved(qf, state);
  state.haloExchange();
  return nsub;
}

}  // namespace icemodel
