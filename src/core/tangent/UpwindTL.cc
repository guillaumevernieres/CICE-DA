#include "tangent/UpwindTL.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "atlas/array.h"

#include "util/Timers.h"

namespace icemodel {

namespace {
using View2 = atlas::array::ArrayView<double, 2>;
using CView2 = atlas::array::ArrayView<const double, 2>;
}  // namespace

std::vector<std::string> UpwindTL::fields() const {
  std::vector<std::string> out = {"aicen", "vicen", "vsnon"};
  std::set<std::string> seen;
  for (const auto & t : tracers_) {
    if (seen.insert(t.field).second) out.push_back(t.field);
  }
  return out;
}

atlas::FieldSet UpwindTL::keep(const IceState & x) const {
  atlas::FieldSet fs;
  for (const auto & name : fields()) {
    const atlas::Field & f = x.field(name);
    atlas::Field c = mesh_.createField(name, f.shape(1));
    auto d = atlas::array::make_view<double, 2>(c);
    const auto s = atlas::array::make_view<const double, 2>(f);
    for (idx_t n = 0; n < s.shape(0); ++n) {
      for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
    }
    fs.add(c);
  }
  return fs;
}

UpwindTL::Trajectory UpwindTL::linearize(IceState & x, double dt) const {
  Trajectory tr;
  tr.faces = faces(x, dt);
  if (tr.faces.maxFrac > 0.0) {
    tr.nsub = std::max(1, static_cast<int>(std::ceil(tr.faces.maxFrac / config_.maxCourant)));
    tr.dts = dt / tr.nsub;
  }
  tr.before = keep(x);
  const int nsub = step(x, dt);
  if (nsub != tr.nsub) throw std::runtime_error("UpwindTL: substeps differ from the trajectory's");
  tr.after = keep(x);
  return tr;
}

// -------------------------------------------------------------------------------------------------
UpwindTL::Displacement UpwindTL::linearizeDisplacement(IceState & x, const atlas::Field & du,
                                                       const atlas::Field & dv) const {
  Displacement tr;
  tr.faces = faces(du, dv, 1.0);
  tr.before = keep(x);
  const int nsub = advance(x, tr.faces, 1.0, &tr.q);
  if (nsub == 0) {
    // no displacement: one substep at the state, for the derivative with respect to d
    atlas::Field c = mesh_.createField("conserved", nq_);
    toConserved(x, c);
    mesh_.haloExchange(c);
    tr.q.push_back(c);
    tr.nsub = 1;
    tr.dts = 1.0;
  } else {
    tr.nsub = nsub;
    tr.dts = 1.0 / nsub;
  }
  tr.after = keep(x);
  return tr;
}

namespace {
/// The conserved quantities carried by the face f of the owned cell n over a substep of the
/// trajectory: the upwind cell's where the trajectory crosses the face, else the mean of the two
inline void faceValues(const atlas::array::ArrayView<const double, 2> & q, idx_t n, idx_t m,
                       double c, bool outward, int nq, double * out) {
  if (c != 0.0) {
    const idx_t up = (c > 0.0) == outward ? n : m;
    for (int l = 0; l < nq; ++l) out[l] = q(up, l);
  } else {
    for (int l = 0; l < nq; ++l) out[l] = 0.5 * (q(n, l) + q(m, l));
  }
}
}  // namespace

void UpwindTL::displacementFluxTL(const Displacement & tr, int sub, const Faces & dfc,
                                  atlas::Field & dqf) const {
  auto dq = atlas::array::make_view<double, 2>(dqf);
  const auto q = atlas::array::make_view<const double, 2>(tr.q[sub]);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  // E and N faces are outward for a positive coefficient, W and S for a negative one
  const bool outward[4] = {true, false, true, false};
  const double sgn[4] = {1.0, -1.0, 1.0, -1.0};
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) continue;
    const auto & c = tr.faces.cf[o];
    const auto & dc = dfc.cf[o];
    const auto & m = tr.faces.nb[o];
    const double scale = tr.dts / mesh_.areaT(n);
    std::vector<double> qf(nq_);
    for (int f = 0; f < 4; ++f) {
      if (dc[f] == 0.0 || !openFace(n, m[f])) continue;
      faceValues(q, n, m[f], c[f], outward[f], nq_, qf.data());
      const double w = sgn[f] * dc[f] * scale;
      for (int l = 0; l < nq_; ++l) dq(n, l) -= w * qf[l];
    }
  }
}

void UpwindTL::displacementFluxAD(const Displacement & tr, int sub, const atlas::Field & dqf,
                                  std::vector<std::array<double, 4>> & cfbar) const {
  const auto dq = atlas::array::make_view<const double, 2>(dqf);
  const auto q = atlas::array::make_view<const double, 2>(tr.q[sub]);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  const bool outward[4] = {true, false, true, false};
  const double sgn[4] = {1.0, -1.0, 1.0, -1.0};
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) continue;
    const auto & c = tr.faces.cf[o];
    const auto & m = tr.faces.nb[o];
    const double scale = tr.dts / mesh_.areaT(n);
    std::vector<double> qf(nq_);
    for (int f = 0; f < 4; ++f) {
      if (!openFace(n, m[f])) continue;
      faceValues(q, n, m[f], c[f], outward[f], nq_, qf.data());
      double g = 0.0;
      for (int l = 0; l < nq_; ++l) g += qf[l] * dq(n, l);
      cfbar[o][f] -= sgn[f] * scale * g;
    }
  }
}

void UpwindTL::displacementTL(const Displacement & tr, const IceState & dx,
                              const atlas::Field & ddu, const atlas::Field & ddv,
                              IceState & dy) const {
  // the face coefficients of the displacement increment (on copies with their halo)
  atlas::Field u = mesh_.createField("ddu", 1), v = mesh_.createField("ddv", 1);
  {
    const auto su = atlas::array::make_view<const double, 2>(ddu);
    const auto sv = atlas::array::make_view<const double, 2>(ddv);
    auto tu = atlas::array::make_view<double, 2>(u);
    auto tv = atlas::array::make_view<double, 2>(v);
    tu.assign(0.0);
    tv.assign(0.0);
    for (const idx_t n : mesh_.ownedNodes()) {
      tu(n, 0) = su(n, 0);
      tv(n, 0) = sv(n, 0);
    }
    mesh_.haloExchange(u);
    mesh_.haloExchange(v);
  }
  const Faces dfc = faces(u, v, 1.0);

  atlas::Field qf = mesh_.createField("dconserved", nq_);
  atlas::array::make_view<double, 2>(qf).assign(0.0);
  toConservedTL(tr.before, dx, qf);
  for (int sub = 0; sub < tr.nsub; ++sub) {
    mesh_.haloExchange(qf);
    substepTL(tr.faces, tr.dts, qf);
    displacementFluxTL(tr, sub, dfc, qf);
  }
  fromConservedTL(tr.after, qf, dx, dy);
}

void UpwindTL::displacementAD(const Displacement & tr, const IceState & dy, IceState & dx,
                              atlas::Field & ddu, atlas::Field & ddv) const {
  for (const auto & name : fields()) {
    auto dst = atlas::array::make_view<double, 2>(dx.field(name));
    for (const idx_t n : mesh_.ownedNodes()) {
      for (idx_t l = 0; l < dst.shape(1); ++l) dst(n, l) = 0.0;
    }
  }
  atlas::Field qf = mesh_.createField("dconserved", nq_);
  atlas::array::make_view<double, 2>(qf).assign(0.0);
  fromConservedAD(tr.after, dy, qf, dx);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  std::vector<std::array<double, 4>> cfbar(nOwned, {0.0, 0.0, 0.0, 0.0});
  for (int sub = tr.nsub - 1; sub >= 0; --sub) {
    displacementFluxAD(tr, sub, qf, cfbar);
    substepAD(tr.faces, tr.dts, qf);
    mesh_.adjointHaloExchange(qf);
  }
  toConservedAD(tr.before, qf, dx);

  // the transpose of the face coefficients: cf = face length x the mean of its two corners'
  // velocity, the corners being U points (with the sign of a fold crossing); serial, since
  // cells share their corners
  auto u = atlas::array::make_view<double, 2>(ddu);
  auto v = atlas::array::make_view<double, 2>(ddv);
  u.assign(0.0);
  v.assign(0.0);
  using C = IceMesh::Corner;
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    const auto & b = cfbar[o];
    const auto & m = tr.faces.nb[o];
    double ub[4] = {0.0, 0.0, 0.0, 0.0}, vb[4] = {0.0, 0.0, 0.0, 0.0};
    if (openFace(n, m[E])) {
      ub[C::NE] += 0.5 * mesh_.HTE(n) * b[E];
      ub[C::SE] += 0.5 * mesh_.HTE(n) * b[E];
    }
    if (openFace(n, m[W])) {
      ub[C::NW] += 0.5 * mesh_.HTW(n) * b[W];
      ub[C::SW] += 0.5 * mesh_.HTW(n) * b[W];
    }
    if (openFace(n, m[N])) {
      vb[C::NW] += 0.5 * mesh_.HTN(n) * b[N];
      vb[C::NE] += 0.5 * mesh_.HTN(n) * b[N];
    }
    if (openFace(n, m[S])) {
      vb[C::SW] += 0.5 * mesh_.HTS(n) * b[S];
      vb[C::SE] += 0.5 * mesh_.HTS(n) * b[S];
    }
    for (int k = 0; k < 4; ++k) {
      const IceMesh::URef & r = mesh_.corner(n, k);
      if (r.node < 0) continue;
      u(r.node, 0) += r.sign * ub[k];
      v(r.node, 0) += r.sign * vb[k];
    }
  }
  mesh_.adjointHaloExchange(ddu);
  mesh_.adjointHaloExchange(ddv);
}

// -------------------------------------------------------------------------------------------------
void UpwindTL::toConservedTL(const atlas::FieldSet & x, const IceState & dx,
                             atlas::Field & dqf) const {
  auto dq = atlas::array::make_view<double, 2>(dqf);
  const CView2 a = atlas::array::make_view<const double, 2>(x.field("aicen"));
  const CView2 v = atlas::array::make_view<const double, 2>(x.field("vicen"));
  const CView2 s = atlas::array::make_view<const double, 2>(x.field("vsnon"));
  const CView2 da = atlas::array::make_view<const double, 2>(dx.field("aicen"));
  const CView2 dv = atlas::array::make_view<const double, 2>(dx.field("vicen"));
  const CView2 ds = atlas::array::make_view<const double, 2>(dx.field("vsnon"));
  std::vector<CView2> tv, dtv;
  for (const auto & t : tracers_) {
    tv.push_back(atlas::array::make_view<const double, 2>(x.field(t.field)));
    dtv.push_back(atlas::array::make_view<const double, 2>(dx.field(t.field)));
  }
  const int ntr = static_cast<int>(tracers_.size());
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * nqc_;
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      const double db[3] = {da(n, k), dv(n, k), ds(n, k)};
      for (int b = 0; b < 3; ++b) dq(n, off + b) = db[b];
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        double w = base[ti.base], dw = db[ti.base];
        for (const size_t st : strata_[t]) {
          const int l = k * tracers_[st].nlayers + tracers_[st].layer;
          dw = dw * tv[st](n, l) + w * dtv[st](n, l);
          w *= tv[st](n, l);
        }
        const int l = k * ti.nlayers + ti.layer;
        dq(n, off + 3 + t) = dtv[t](n, l) * w + tv[t](n, l) * dw;
      }
    }
  }
}

void UpwindTL::toConservedAD(const atlas::FieldSet & x, const atlas::Field & dqf,
                             IceState & dx) const {
  const auto dq = atlas::array::make_view<const double, 2>(dqf);
  const CView2 a = atlas::array::make_view<const double, 2>(x.field("aicen"));
  const CView2 v = atlas::array::make_view<const double, 2>(x.field("vicen"));
  const CView2 s = atlas::array::make_view<const double, 2>(x.field("vsnon"));
  View2 da = atlas::array::make_view<double, 2>(dx.field("aicen"));
  View2 dv = atlas::array::make_view<double, 2>(dx.field("vicen"));
  View2 ds = atlas::array::make_view<double, 2>(dx.field("vsnon"));
  std::vector<CView2> tv;
  std::vector<View2> dtv;
  for (const auto & t : tracers_) {
    tv.push_back(atlas::array::make_view<const double, 2>(x.field(t.field)));
    dtv.push_back(atlas::array::make_view<double, 2>(dx.field(t.field)));
  }
  const int ntr = static_cast<int>(tracers_.size());
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    std::vector<double> wc;
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * nqc_;
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      double db[3] = {dq(n, off + 0), dq(n, off + 1), dq(n, off + 2)};
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        const auto & strata = strata_[t];
        // forward chain of w: wc[j] = base times the first j strata tracers
        wc.assign(strata.size() + 1, base[ti.base]);
        for (size_t j = 0; j < strata.size(); ++j) {
          const size_t st = strata[j];
          wc[j + 1] = wc[j] * tv[st](n, k * tracers_[st].nlayers + tracers_[st].layer);
        }
        const int l = k * ti.nlayers + ti.layer;
        const double g = dq(n, off + 3 + t);
        dtv[t](n, l) += wc.back() * g;
        double dw = tv[t](n, l) * g;
        for (size_t j = strata.size(); j-- > 0;) {
          const size_t st = strata[j];
          const int ls = k * tracers_[st].nlayers + tracers_[st].layer;
          dtv[st](n, ls) += wc[j] * dw;
          dw *= tv[st](n, ls);
        }
        db[ti.base] += dw;
      }
      da(n, k) += db[0];
      dv(n, k) += db[1];
      ds(n, k) += db[2];
    }
  }
}

// -------------------------------------------------------------------------------------------------
void UpwindTL::fromConservedTL(const atlas::FieldSet & x, const atlas::Field & dqf,
                               const IceState & din, IceState & dy) const {
  const auto dq = atlas::array::make_view<const double, 2>(dqf);
  const CView2 a = atlas::array::make_view<const double, 2>(x.field("aicen"));
  const CView2 v = atlas::array::make_view<const double, 2>(x.field("vicen"));
  const CView2 s = atlas::array::make_view<const double, 2>(x.field("vsnon"));
  View2 da = atlas::array::make_view<double, 2>(dy.field("aicen"));
  View2 dv = atlas::array::make_view<double, 2>(dy.field("vicen"));
  View2 ds = atlas::array::make_view<double, 2>(dy.field("vsnon"));
  std::vector<CView2> tv, tin;
  std::vector<View2> dtv;
  for (const auto & t : tracers_) {
    tv.push_back(atlas::array::make_view<const double, 2>(x.field(t.field)));
    tin.push_back(atlas::array::make_view<const double, 2>(din.field(t.field)));
    dtv.push_back(atlas::array::make_view<double, 2>(dy.field(t.field)));
  }
  const std::vector<std::string> names = fields();
  const int ntr = static_cast<int>(tracers_.size());
  const double tiny = std::max(puny_ * puny_, emptyWeight_);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) {
      // land: the increment is kept
      for (const auto & name : names) {
        const auto src = atlas::array::make_view<const double, 2>(din.field(name));
        auto dst = atlas::array::make_view<double, 2>(dy.field(name));
        for (idx_t l = 0; l < src.shape(1); ++l) dst(n, l) = src(n, l);
      }
      continue;
    }
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * nqc_;
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      const double db[3] = {dq(n, off + 0), dq(n, off + 1), dq(n, off + 2)};
      da(n, k) = db[0];
      dv(n, k) = db[1];
      ds(n, k) = db[2];
      for (int t = 0; t < ntr; ++t) {
        const TracerInfo & ti = tracers_[t];
        double w = base[ti.base], dw = db[ti.base];
        for (const size_t st : strata_[t]) {
          const int ls = k * tracers_[st].nlayers + tracers_[st].layer;
          dw = dw * tv[st](n, ls) + w * dtv[st](n, ls);
          w *= tv[st](n, ls);
        }
        const int l = k * ti.nlayers + ti.layer;
        if (w > tiny && base[0] > emptyArea_) {
          dtv[t](n, l) = (dq(n, off + 3 + t) - tv[t](n, l) * dw) / w;
        } else {
          dtv[t](n, l) = ti.field == "Tsfcn" ? tin[t](n, l) : 0.0;
        }
      }
    }
  }
}

void UpwindTL::fromConservedAD(const atlas::FieldSet & x, const IceState & dy, atlas::Field & dqf,
                               IceState & din) const {
  auto dq = atlas::array::make_view<double, 2>(dqf);
  const CView2 a = atlas::array::make_view<const double, 2>(x.field("aicen"));
  const CView2 v = atlas::array::make_view<const double, 2>(x.field("vicen"));
  const CView2 s = atlas::array::make_view<const double, 2>(x.field("vsnon"));
  const CView2 da = atlas::array::make_view<const double, 2>(dy.field("aicen"));
  const CView2 dv = atlas::array::make_view<const double, 2>(dy.field("vicen"));
  const CView2 ds = atlas::array::make_view<const double, 2>(dy.field("vsnon"));
  std::vector<CView2> tv, dtv;
  std::vector<View2> tin;
  for (const auto & t : tracers_) {
    tv.push_back(atlas::array::make_view<const double, 2>(x.field(t.field)));
    dtv.push_back(atlas::array::make_view<const double, 2>(dy.field(t.field)));
    tin.push_back(atlas::array::make_view<double, 2>(din.field(t.field)));
  }
  const std::vector<std::string> names = fields();
  const int ntr = static_cast<int>(tracers_.size());
  const double tiny = std::max(puny_ * puny_, emptyWeight_);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    for (idx_t l = 0; l < dq.shape(1); ++l) dq(n, l) = 0.0;
    if (mesh_.tmask(n) < 0.5) {
      for (const auto & name : names) {
        const auto src = atlas::array::make_view<const double, 2>(dy.field(name));
        auto dst = atlas::array::make_view<double, 2>(din.field(name));
        for (idx_t l = 0; l < src.shape(1); ++l) dst(n, l) += src(n, l);
      }
      continue;
    }
    std::vector<double> bar(ntr), wc;
    for (int k = 0; k < dims_.ncat; ++k) {
      const int off = k * nqc_;
      const double base[3] = {a(n, k), v(n, k), s(n, k)};
      double dbbar[3] = {da(n, k), dv(n, k), ds(n, k)};
      for (int t = 0; t < ntr; ++t) {
        bar[t] = dtv[t](n, k * tracers_[t].nlayers + tracers_[t].layer);
      }
      for (int t = ntr - 1; t >= 0; --t) {
        const TracerInfo & ti = tracers_[t];
        const auto & strata = strata_[t];
        wc.assign(strata.size() + 1, base[ti.base]);
        for (size_t j = 0; j < strata.size(); ++j) {
          const size_t st = strata[j];
          wc[j + 1] = wc[j] * tv[st](n, k * tracers_[st].nlayers + tracers_[st].layer);
        }
        const double w = wc.back();
        const int l = k * ti.nlayers + ti.layer;
        if (w > tiny && base[0] > emptyArea_) {
          dq(n, off + 3 + t) += bar[t] / w;
          double dw = -tv[t](n, l) * bar[t] / w;
          for (size_t j = strata.size(); j-- > 0;) {
            const size_t st = strata[j];
            const int ls = k * tracers_[st].nlayers + tracers_[st].layer;
            bar[st] += wc[j] * dw;
            dw *= tv[st](n, ls);
          }
          dbbar[ti.base] += dw;
        } else if (ti.field == "Tsfcn") {
          tin[t](n, l) += bar[t];
        }
      }
      for (int b = 0; b < 3; ++b) dq(n, off + b) += dbbar[b];
    }
  }
}

// -------------------------------------------------------------------------------------------------
void UpwindTL::substepTL(const Faces & fc, double dts, atlas::Field & dqf) const {
  auto q = atlas::array::make_view<double, 2>(dqf);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  std::vector<double> dq(static_cast<size_t>(nOwned) * nq_, 0.0);
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) continue;
    double * d = &dq[static_cast<size_t>(o) * nq_];
    const auto & c = fc.cf[o];
    const auto & m = fc.nb[o];
    const idx_t up[4] = {c[E] > 0.0 ? n : m[E], c[W] > 0.0 ? m[W] : n,
                         c[N] > 0.0 ? n : m[N], c[S] > 0.0 ? m[S] : n};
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
    const double * d = &dq[static_cast<size_t>(o) * nq_];
    for (int l = 0; l < nq_; ++l) q(owned[o], l) += d[l];
  }
}

void UpwindTL::substepAD(const Faces & fc, double dts, atlas::Field & dqf) const {
  auto q = atlas::array::make_view<double, 2>(dqf);
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  // q (owned) holds the adjoint of the substep's output; the halo starts at zero
  std::vector<double> qn(static_cast<size_t>(nOwned) * nq_);
  for (idx_t o = 0; o < nOwned; ++o) {
    for (int l = 0; l < nq_; ++l) qn[static_cast<size_t>(o) * nq_ + l] = q(owned[o], l);
  }
  for (idx_t n = 0; n < q.shape(0); ++n) {
    if (!mesh_.isOwned(n)) {
      for (int l = 0; l < nq_; ++l) q(n, l) = 0.0;
    }
  }
  // the transpose of d(n) = -sum_f w_f q(up_f): q(up_f) -= w_f qn(n); serial, since cells share
  // their upwind neighbours
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    if (mesh_.tmask(n) < 0.5) continue;
    const double * g = &qn[static_cast<size_t>(o) * nq_];
    const auto & c = fc.cf[o];
    const auto & m = fc.nb[o];
    const idx_t up[4] = {c[E] > 0.0 ? n : m[E], c[W] > 0.0 ? m[W] : n,
                         c[N] > 0.0 ? n : m[N], c[S] > 0.0 ? m[S] : n};
    const double sgn[4] = {1.0, -1.0, 1.0, -1.0};
    const double scale = dts / mesh_.areaT(n);
    for (int f = 0; f < 4; ++f) {
      if (c[f] == 0.0) continue;
      const double w = sgn[f] * c[f] * scale;
      for (int l = 0; l < nq_; ++l) q(up[f], l) -= w * g[l];
    }
  }
}

// -------------------------------------------------------------------------------------------------
void UpwindTL::tl(const Trajectory & tr, const IceState & dx, IceState & dy) const {
  if (tr.nsub == 0) {
    for (const auto & name : fields()) {
      const auto src = atlas::array::make_view<const double, 2>(dx.field(name));
      auto dst = atlas::array::make_view<double, 2>(dy.field(name));
      for (const idx_t n : mesh_.ownedNodes()) {
        for (idx_t l = 0; l < src.shape(1); ++l) dst(n, l) = src(n, l);
      }
    }
    return;
  }
  atlas::Field qf = mesh_.createField("dconserved", nq_);
  atlas::array::make_view<double, 2>(qf).assign(0.0);
  toConservedTL(tr.before, dx, qf);
  for (int sub = 0; sub < tr.nsub; ++sub) {
    {
      ScopedTimer st(timers(), "transport TL: halo exchange");
      mesh_.haloExchange(qf);
    }
    substepTL(tr.faces, tr.dts, qf);
  }
  fromConservedTL(tr.after, qf, dx, dy);
}

void UpwindTL::ad(const Trajectory & tr, const IceState & dy, IceState & dx) const {
  for (const auto & name : fields()) {
    auto dst = atlas::array::make_view<double, 2>(dx.field(name));
    const auto src = atlas::array::make_view<const double, 2>(dy.field(name));
    for (const idx_t n : mesh_.ownedNodes()) {
      for (idx_t l = 0; l < dst.shape(1); ++l) dst(n, l) = tr.nsub == 0 ? src(n, l) : 0.0;
    }
  }
  if (tr.nsub == 0) return;
  atlas::Field qf = mesh_.createField("dconserved", nq_);
  atlas::array::make_view<double, 2>(qf).assign(0.0);
  fromConservedAD(tr.after, dy, qf, dx);
  for (int sub = tr.nsub - 1; sub >= 0; --sub) {
    substepAD(tr.faces, tr.dts, qf);
    ScopedTimer st(timers(), "transport TL: halo exchange");
    mesh_.adjointHaloExchange(qf);
  }
  toConservedAD(tr.before, qf, dx);
}

}  // namespace icemodel
