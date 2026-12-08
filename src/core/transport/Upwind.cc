#include "transport/Upwind.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#include "atlas/array.h"
#include "eckit/mpi/Comm.h"

#include "dynamics/StrainRates.h"
#include "util/Timers.h"

namespace icemodel {

Upwind::Upwind(const IceMesh & mesh, const IceDims & dims, const std::vector<TracerInfo> & tr,
               const TransportConfig & config, double puny)
    : mesh_(mesh), dims_(dims), tracers_(tr), config_(config), puny_(puny) {
  // strata before the tracers carried on them
  std::sort(tracers_.begin(), tracers_.end(),
            [](const TracerInfo & a, const TracerInfo & b) { return a.index < b.index; });
  for (const TracerInfo & t : tracers_) {
    std::vector<size_t> pos;
    for (const int st : t.strata) {
      size_t p = 0;
      while (p < tracers_.size() && tracers_[p].index != st) ++p;
      if (p == tracers_.size()) {
        throw std::runtime_error("Upwind: tracer " + t.field + " is carried on Icepack tracer "
                                 + std::to_string(st) + ", which is not transported");
      }
      pos.push_back(p);
    }
    strata_.push_back(pos);
  }
  nqc_ = 3 + static_cast<int>(tracers_.size());
  nq_ = dims_.ncat * nqc_;
}

int Upwind::parentQuantity(size_t t) const {
  const TracerInfo & ti = tracers_[t];
  if (ti.strata.empty()) return ti.base;
  // the stratum s whose own strata plus itself are this tracer's strata, on the same base
  const std::set<int> mine(ti.strata.begin(), ti.strata.end());
  for (const size_t s : strata_[t]) {
    const TracerInfo & ts = tracers_[s];
    std::set<int> theirs(ts.strata.begin(), ts.strata.end());
    theirs.insert(ts.index);
    if (ts.base == ti.base && theirs == mine) return 3 + static_cast<int>(s);
  }
  throw std::runtime_error("Upwind: the strata of tracer " + ti.field
                           + " are not the conserved quantity of another tracer");
}

// -------------------------------------------------------------------------------------------------
void Upwind::toConserved(const IceState & state, atlas::Field & qf) const {
  auto q = atlas::array::make_view<double, 2>(qf);
  const auto a = atlas::array::make_view<const double, 2>(state.field("aicen"));
  const auto v = atlas::array::make_view<const double, 2>(state.field("vicen"));
  const auto s = atlas::array::make_view<const double, 2>(state.field("vsnon"));
  std::vector<atlas::array::ArrayView<const double, 2>> tv;
  for (const auto & t : tracers_) tv.push_back(atlas::array::make_view<const double, 2>(state.field(t.field)));
  const int ntr = static_cast<int>(tracers_.size());
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * nqc_;
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      q(n, off + 0) = base[0];
      q(n, off + 1) = base[1];
      q(n, off + 2) = base[2];
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        double w = base[ti.base];
        for (const size_t st : strata_[t]) {
          const TracerInfo & ts = tracers_[st];
          w *= tv[st](n, k * ts.nlayers + ts.layer);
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
  for (const auto & t : tracers_) tv.push_back(atlas::array::make_view<double, 2>(state.field(t.field)));
  const int ntr = static_cast<int>(tracers_.size());
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) continue;
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * nqc_;
      // tiny negative round-off of the update
      a(n, k) = std::max(0.0, q(n, off + 0));
      v(n, k) = std::max(0.0, q(n, off + 1));
      s(n, k) = std::max(0.0, q(n, off + 2));
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        double w = base[ti.base];
        for (const size_t st : strata_[t]) {
          const TracerInfo & ts = tracers_[st];
          w *= tv[st](n, k * ts.nlayers + ts.layer);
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
Upwind::Faces Upwind::faces(const IceState & state, double dt) const {
  return faces(state.field("uvel"), state.field("vvel"), dt);
}

bool Upwind::openFace(idx_t n, idx_t nb) const {
  return mesh_.tmask(n) > 0.5 && nb >= 0 && mesh_.tmask(nb) > 0.5;
}

Upwind::Faces Upwind::faces(const atlas::Field & uf, const atlas::Field & vf, double dt) const {
  const auto u = atlas::array::make_view<const double, 2>(uf);
  const auto v = atlas::array::make_view<const double, 2>(vf);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  using C = IceMesh::Corner;
  Faces f;
  f.cf.resize(nOwned);
  f.nb.resize(nOwned);
  double maxFrac = 0.0;
#pragma omp parallel for schedule(static) reduction(max : maxFrac)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    double uc[4], vc[4];
    cornerVelocities(mesh_, n, u, v, uc, vc);
    auto & cf = f.cf[o];
    auto & nb = f.nb[o];
    nb = {mesh_.nbr(n, 1, 0), mesh_.nbr(n, -1, 0), mesh_.nbr(n, 0, 1), mesh_.nbr(n, 0, -1)};
    cf = {0.5 * (uc[C::NE] + uc[C::SE]) * mesh_.HTE(n),
          0.5 * (uc[C::NW] + uc[C::SW]) * mesh_.HTW(n),
          0.5 * (vc[C::NW] + vc[C::NE]) * mesh_.HTN(n),
          0.5 * (vc[C::SW] + vc[C::SE]) * mesh_.HTS(n)};
    for (int k = 0; k < 4; ++k) {
      if (!openFace(n, nb[k])) cf[k] = 0.0;
    }
    if (mesh_.tmask(n) > 0.5 && mesh_.areaT(n) > 0.0) {
      const double out = std::max(cf[E], 0.0) + std::max(-cf[W], 0.0)
                       + std::max(cf[N], 0.0) + std::max(-cf[S], 0.0);
      maxFrac = std::max(maxFrac, out * dt / mesh_.areaT(n));
    }
  }
  mesh_.comm().allReduceInPlace(maxFrac, eckit::mpi::max());
  f.maxFrac = maxFrac;
  return f;
}

// -------------------------------------------------------------------------------------------------
int Upwind::step(IceState & state, double dt) const {
  return advance(state, faces(state, dt), dt);
}

int Upwind::displace(IceState & state, const atlas::Field & du, const atlas::Field & dv) const {
  return advance(state, faces(du, dv, 1.0), 1.0);
}

int Upwind::advance(IceState & state, const Faces & fc, double dt,
                    std::vector<atlas::Field> * record) const {
  if (fc.maxFrac == 0.0) return 0;
  const int nsub = std::max(1, static_cast<int>(std::ceil(fc.maxFrac / config_.maxCourant)));
  const double dts = dt / nsub;
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());

  atlas::Field qf = mesh_.createField("conserved", nq_);
  toConserved(state, qf);
  {
    ScopedTimer st(timers(), "transport: halo exchange");
    mesh_.haloExchange(qf);
  }
  auto q = atlas::array::make_view<double, 2>(qf);
  std::vector<double> dq(static_cast<size_t>(nOwned) * nq_);
  const int ncat = dims_.ncat;

  for (int sub = 0; sub < nsub; ++sub) {
    if (record != nullptr) {
      atlas::Field c = mesh_.createField("conserved", nq_);
      auto cv = atlas::array::make_view<double, 2>(c);
      for (idx_t n = 0; n < q.shape(0); ++n) {
        for (int l = 0; l < nq_; ++l) cv(n, l) = q(n, l);
      }
      record->push_back(c);
    }
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      const idx_t n = owned[o];
      double * d = &dq[static_cast<size_t>(o) * nq_];
      for (int l = 0; l < nq_; ++l) d[l] = 0.0;
      if (mesh_.tmask(n) < 0.5) continue;
      const auto & c = fc.cf[o];
      const auto & m = fc.nb[o];
      // outflow is positive: east and north faces leave with positive c, west and south with
      // negative c
      const idx_t up[4] = {c[E] > 0.0 ? n : m[E], c[W] > 0.0 ? m[W] : n,
                           c[N] > 0.0 ? n : m[N], c[S] > 0.0 ? m[S] : n};
      const double sgn[4] = {1.0, -1.0, 1.0, -1.0};
      const double scale = dts / mesh_.areaT(n);
      for (int f = 0; f < 4; ++f) {
        if (c[f] == 0.0) continue;
        const double w = sgn[f] * c[f] * scale;
        for (int k = 0; k < ncat; ++k) {
          const int off = k * nqc_;
          // an empty category carries nothing (every conserved quantity is zero)
          if (q(up[f], off) == 0.0 && q(up[f], off + 1) == 0.0 && q(up[f], off + 2) == 0.0) {
            continue;
          }
          for (int l = off; l < off + nqc_; ++l) d[l] -= w * q(up[f], l);
        }
      }
    }
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      const idx_t n = owned[o];
      const double * d = &dq[static_cast<size_t>(o) * nq_];
      for (int l = 0; l < nq_; ++l) q(n, l) += d[l];
    }
    if (sub + 1 < nsub) {
      ScopedTimer st(timers(), "transport: halo exchange");
      mesh_.haloExchange(qf);
    }
  }

  fromConserved(qf, state);
  return nsub;
}

}  // namespace icemodel
