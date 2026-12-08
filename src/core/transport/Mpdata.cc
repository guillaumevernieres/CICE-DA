#include "transport/Mpdata.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atlas/array.h"

#include "util/Timers.h"

namespace icemodel {

namespace {

// Halo exchange of some levels of a field (through a compact copy)
void exchangeLevels(const IceMesh & mesh, atlas::Field & f, const std::vector<int> & levels) {
  if (levels.empty()) return;
  ScopedTimer st(timers(), "transport: halo exchange");
  const int nl = static_cast<int>(levels.size());
  atlas::Field tmp = mesh.createField("levels", nl);
  auto t = atlas::array::make_view<double, 2>(tmp);
  auto v = atlas::array::make_view<double, 2>(f);
  const idx_t nn = mesh.nNodes();
  for (idx_t n = 0; n < nn; ++n) {
    for (int k = 0; k < nl; ++k) t(n, k) = v(n, levels[k]);
  }
  mesh.haloExchange(tmp);
  for (idx_t n = 0; n < nn; ++n) {
    if (mesh.isOwned(n)) continue;
    for (int k = 0; k < nl; ++k) v(n, levels[k]) = t(n, k);
  }
}

constexpr double kHuge = std::numeric_limits<double>::max();

}  // namespace

// -------------------------------------------------------------------------------------------------
Mpdata::Mpdata(const IceMesh & mesh, const IceDims & dims, const std::vector<TracerInfo> & tr,
               const TransportConfig & config, double puny)
    : Upwind(mesh, dims, tr, config, puny) {
  parent_.assign(nq_, -1);
  for (int k = 0; k < dims_.ncat; ++k) {
    const int off = k * nqc_;
    parent_[off + 1] = off;  // ice volume: thickness on the ice area
    parent_[off + 2] = off;  // snow volume: snow depth on the ice area
    for (size_t t = 0; t < tracers_.size(); ++t) {
      parent_[off + 3 + static_cast<int>(t)] = off + parentQuantity(t);
    }
  }
  std::vector<int> gen(nq_, -1);
  bool changed = true;
  while (changed) {
    changed = false;
    for (int l = 0; l < nq_; ++l) {
      if (gen[l] >= 0) continue;
      if (parent_[l] < 0) {
        gen[l] = 0;
        changed = true;
      } else if (gen[parent_[l]] >= 0) {
        gen[l] = gen[parent_[l]] + 1;
        changed = true;
      }
    }
  }
  isParent_.assign(nq_, 0);
  for (int l = 0; l < nq_; ++l) {
    if (gen[l] < 0) throw std::runtime_error("Mpdata: circular tracer dependency");
    if (static_cast<int>(generations_.size()) <= gen[l]) generations_.resize(gen[l] + 1);
    generations_[gen[l]].push_back(l);
    if (parent_[l] >= 0) isParent_[parent_[l]] = 1;
  }
  parentSlot_.assign(nq_, -1);
  for (int l = 0; l < nq_; ++l) {
    if (isParent_[l]) parentSlot_[l] = nParents_++;
  }
}

// -------------------------------------------------------------------------------------------------
int Mpdata::step(IceState & state, double dt) const {
  const Faces fc = faces(state, dt);
  if (fc.maxFrac == 0.0) return 0;
  const int nsub = std::max(1, static_cast<int>(std::ceil(fc.maxFrac / config_.maxCourant)));
  const double dts = dt / nsub;
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());

  // face transport coefficients of the halo cells too (transverse Courant numbers)
  atlas::Field cfHalo = mesh_.createField("cf", 4);
  auto cfh = atlas::array::make_view<double, 2>(cfHalo);
  for (idx_t o = 0; o < nOwned; ++o) {
    for (int f = 0; f < 4; ++f) cfh(owned[o], f) = fc.cf[o][f];
  }
  {
    ScopedTimer st(timers(), "transport: halo exchange");
    mesh_.haloExchange(cfHalo);
  }

  // geometry of the faces of the owned cells
  std::vector<FaceGeometry> geo(static_cast<size_t>(nOwned) * 4);
#pragma omp parallel for schedule(static)
  for (idx_t o = 0; o < nOwned; ++o) {
    const idx_t n = owned[o];
    for (int f = 0; f < 4; ++f) {
      FaceGeometry & g = geo[4 * o + f];
      g.phi = fc.cf[o][f] * dts;
      if (fc.cf[o][f] == 0.0 || mesh_.tmask(n) < 0.5) {
        g.phi = 0.0;
        continue;
      }
      const idx_t m = fc.nb[o][f];
      g.L = (f == E || f == N) ? n : m;
      g.R = (f == E || f == N) ? m : n;
      const double AL = mesh_.areaT(g.L), AR = mesh_.areaT(g.R);
      g.AL = AL;
      g.AR = AR;
      // transverse Courant number: mean of the four transverse faces of L and R, in L's frame
      // (across the fold the northern cell's frame is turned by 180 degrees); and the cells of
      // the cross-derivative term (a1 + a2) - (b1 + b2), named from n so that both sides of
      // the face use the same cells
      if (f == E || f == W) {
        g.T = dts * ((cfh(g.L, N) + cfh(g.L, S)) + (cfh(g.R, N) + cfh(g.R, S))) / (2.0 * (AL + AR));
        const int d = f == E ? 0 : -1;
        g.a1 = mesh_.nbr(n, d, 1);
        g.a2 = mesh_.nbr(n, d + 1, 1);
        g.b1 = mesh_.nbr(n, d, -1);
        g.b2 = mesh_.nbr(n, d + 1, -1);
      } else {
        const double s = (f == N && mesh_.nbrFlip(n, 0, 1)) ? -1.0 : 1.0;
        g.T = dts * ((cfh(g.L, E) + cfh(g.L, W)) + s * (cfh(g.R, E) + cfh(g.R, W)))
              / (2.0 * (AL + AR));
        const int d = f == N ? 0 : -1;
        g.a1 = mesh_.nbr(n, 1, d);
        g.a2 = mesh_.nbr(n, 1, d + 1);
        g.b1 = mesh_.nbr(n, -1, d);
        g.b2 = mesh_.nbr(n, -1, d + 1);
      }
    }
  }

  atlas::Field qf = mesh_.createField("conserved", nq_);
  toConserved(state, qf);
  {
    ScopedTimer st(timers(), "transport: halo exchange");
    mesh_.haloExchange(qf);
  }
  for (int sub = 0; sub < nsub; ++sub) {
    substep(fc, geo, qf);
    if (sub + 1 < nsub) {
      ScopedTimer st(timers(), "transport: halo exchange");
      mesh_.haloExchange(qf);
    }
  }
  fromConserved(qf, state);
  return nsub;
}

// -------------------------------------------------------------------------------------------------
void Mpdata::substep(const Faces & fc, const std::vector<FaceGeometry> & geo,
                     atlas::Field & qf) const {
  const auto & owned = mesh_.ownedNodes();
  const idx_t nOwned = static_cast<idx_t>(owned.size());
  const idx_t nn = mesh_.nNodes();
  const int ncat = dims_.ncat;
  const double tiny = puny_ * puny_;  // smallest parent quantity (per unit area) of a ratio
  const double sgn[4] = {1.0, -1.0, 1.0, -1.0};  // outflow sign of the faces E, W, N, S

  auto q = atlas::array::make_view<double, 2>(qf);
  atlas::Field q0f = mesh_.createField("q0", nq_);
  auto q0 = atlas::array::make_view<double, 2>(q0f);
#pragma omp parallel for schedule(static)
  for (idx_t n = 0; n < nn; ++n) {
    for (int l = 0; l < nq_; ++l) q0(n, l) = q(n, l);
  }
  atlas::Field psif = mesh_.createField("psi", nq_);    // ratio after the upwind pass
  atlas::Field psi0f = mesh_.createField("psi0", nq_);  // ratio at the start
  atlas::Field betaf = mesh_.createField("beta", 2 * nq_);
  auto psi = atlas::array::make_view<double, 2>(psif);
  auto psi0 = atlas::array::make_view<double, 2>(psi0f);
  auto beta = atlas::array::make_view<double, 2>(betaf);

  // total face fluxes of the parent quantities (owned cells), oriented like the transport
  // coefficients: positive eastward / northward
  const int np = nParents_;
  std::vector<double> parentFlux(static_cast<size_t>(nOwned) * 4 * np, 0.0);
  auto pflux = [&](idx_t o, int f, int l) -> double & {
    return parentFlux[(static_cast<size_t>(o) * 4 + f) * np + parentSlot_[l]];
  };

  // Cells of each category with ice within two cells (the reach of the two passes): elsewhere
  // every flux of the category is zero, and the cell is skipped
  std::vector<char> active(static_cast<size_t>(nOwned) * ncat, 0);
  {
    ScopedTimer st(timers(), "mpdata: setup");
    atlas::Field nearf = mesh_.createField("near", ncat);
    auto near = atlas::array::make_view<double, 2>(nearf);
    auto dilate = [&](idx_t n, int k, bool first) {
      for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
          const idx_t m = mesh_.nbr(n, di, dj);
          if (m < 0) continue;
          if (first ? q0(m, k * nqc_) != 0.0 : near(m, k) > 0.5) return true;
        }
      }
      return false;
    };
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      for (int k = 0; k < ncat; ++k) near(owned[o], k) = dilate(owned[o], k, true) ? 1.0 : 0.0;
    }
    {
      ScopedTimer st2(timers(), "transport: halo exchange");
      mesh_.haloExchange(nearf);
    }
#pragma omp parallel for schedule(static)
    for (idx_t o = 0; o < nOwned; ++o) {
      for (int k = 0; k < ncat; ++k) {
        active[static_cast<size_t>(o) * ncat + k] = dilate(owned[o], k, false) ? 1 : 0;
      }
    }
  }
  auto isActive = [&](idx_t o, int l) {
    return active[static_cast<size_t>(o) * ncat + l / nqc_] != 0;
  };

  for (size_t g = 0; g < generations_.size(); ++g) {
    const std::vector<int> & Lg = generations_[g];
    const int nl = static_cast<int>(Lg.size());

    // 0. ratios at the start (every node: the halo of q0 is up to date)
    {
      ScopedTimer st(timers(), "mpdata: setup");
#pragma omp parallel for schedule(static)
      for (idx_t n = 0; n < nn; ++n) {
        for (const int l : Lg) {
          const int p = parent_[l];
          psi0(n, l) = p < 0 ? q0(n, l) : (q0(n, p) > tiny ? q0(n, l) / q0(n, p) : 0.0);
          psi(n, l) = psi0(n, l);
        }
      }
    }

    // 1. upwind pass with the parent's total flux (the velocity for the ice area): the ratio
    // after it is a convex combination of the old ratios of the cell and its upwind neighbours,
    // since no cell sends out more parent than it had (see the limiter)
    std::vector<double> X(static_cast<size_t>(nOwned) * nl, 0.0);
    std::vector<double> outC(static_cast<size_t>(nOwned) * nl, 0.0);
    {
      ScopedTimer st(timers(), "mpdata: upwind pass");
#pragma omp parallel for schedule(static)
      for (idx_t o = 0; o < nOwned; ++o) {
        const idx_t n = owned[o];
        if (mesh_.tmask(n) < 0.5) continue;
        const double A = mesh_.areaT(n);
        for (int il = 0; il < nl; ++il) {
          const int l = Lg[il];
          if (!isActive(o, l)) continue;
          const int p = parent_[l];
          double dX = 0.0, dM = 0.0, out = 0.0;
          for (int f = 0; f < 4; ++f) {
            const FaceGeometry & fg = geo[4 * o + f];
            if (fg.phi == 0.0) continue;
            const double F = p < 0 ? fg.phi : pflux(o, f, p);
            const double C = F >= 0.0 ? F * psi0(fg.L, l) : F * psi0(fg.R, l);
            const double c = sgn[f] * C;
            dX -= c;
            out += std::max(c, 0.0);
            dM -= sgn[f] * F;
            if (isParent_[l]) pflux(o, f, l) = C;
          }
          const double x = A * q0(n, l) + dX;
          X[static_cast<size_t>(o) * nl + il] = x;
          outC[static_cast<size_t>(o) * nl + il] = out;
          if (p < 0) {
            psi(n, l) = x / A;
          } else {
            const double m = A * q0(n, p) + dM;
            psi(n, l) = m > tiny * A ? x / m : 0.0;
          }
        }
      }
      exchangeLevels(mesh_, psif, Lg);
    }

    // 2. antidiffusive pseudo-fluxes from the ratios after the upwind pass
    std::vector<double> F3(static_cast<size_t>(nOwned) * nl * 4, 0.0);
    {
      ScopedTimer st(timers(), "mpdata: pseudo-fluxes");
#pragma omp parallel for schedule(static)
      for (idx_t o = 0; o < nOwned; ++o) {
        for (int il = 0; il < nl; ++il) {
          const int l = Lg[il];
          if (!isActive(o, l)) continue;
          const int p = parent_[l];
          for (int f = 0; f < 4; ++f) {
            const FaceGeometry & fg = geo[4 * o + f];
            if (fg.phi == 0.0) continue;
            double Phi, G;
            if (p < 0) {
              Phi = fg.phi;
              G = 0.5 * (fg.AL + fg.AR);
            } else {
              Phi = pflux(o, f, p);
              G = 0.5 * (fg.AL * q(fg.L, p) + fg.AR * q(fg.R, p));
            }
            if (!(G > 0.0) || Phi == 0.0) continue;
            const double pL = psi(fg.L, l), pR = psi(fg.R, l);
            const double dA = std::abs(pR) + std::abs(pL);
            const double Aterm = dA > 0.0 ? (pR - pL) / dA : 0.0;
            const double v1 = fg.a1 >= 0 ? psi(fg.a1, l) : 0.0;
            const double v2 = fg.a2 >= 0 ? psi(fg.a2, l) : 0.0;
            const double w1 = fg.b1 >= 0 ? psi(fg.b1, l) : 0.0;
            const double w2 = fg.b2 >= 0 ? psi(fg.b2, l) : 0.0;
            const double dB = (std::abs(v1) + std::abs(v2)) + (std::abs(w1) + std::abs(w2));
            const double Bterm = dB > 0.0 ? ((v1 + v2) - (w1 + w2)) / dB : 0.0;
            const double Ps = (std::abs(Phi) - Phi * Phi / G) * Aterm + ((-0.5 * Phi) * fg.T) * Bterm;
            F3[(static_cast<size_t>(o) * nl + il) * 4 + f] = Ps >= 0.0 ? Ps * pL : Ps * pR;
          }
        }
      }
    }

    // 3. limiter (non-oscillatory): bounds of the ratio from the cell and its face neighbours,
    // before and after the upwind pass. A parent quantity also never sends out more than it had
    // (upwind and corrective outflow), which keeps its children's upwind pass convex.
    {
      ScopedTimer st(timers(), "mpdata: limiter");
#pragma omp parallel for schedule(static)
      for (idx_t o = 0; o < nOwned; ++o) {
        const idx_t n = owned[o];
        const double A = mesh_.areaT(n);
        for (int il = 0; il < nl; ++il) {
          const int l = Lg[il];
          const int p = parent_[l];
          beta(n, l) = kHuge;
          beta(n, nq_ + l) = kHuge;
          if (mesh_.tmask(n) < 0.5 || !isActive(o, l)) continue;
          double lo = psi(n, l), hi = psi(n, l);
          auto bound = [&](idx_t m) {
            if (m < 0 || mesh_.tmask(m) < 0.5) return;
            if (p < 0 || q0(m, p) > tiny) {
              lo = std::min(lo, psi0(m, l));
              hi = std::max(hi, psi0(m, l));
            }
            if (p < 0 || q(m, p) > tiny) {
              lo = std::min(lo, psi(m, l));
              hi = std::max(hi, psi(m, l));
            }
          };
          bound(n);
          for (int f = 0; f < 4; ++f) bound(fc.nb[o][f]);
          double in = 0.0, out = 0.0;
          for (int f = 0; f < 4; ++f) {
            const double c = sgn[f] * F3[(static_cast<size_t>(o) * nl + il) * 4 + f];
            out += std::max(c, 0.0);
            in += std::max(-c, 0.0);
          }
          const double Mn = p < 0 ? A : A * q(n, p);
          if (in > 0.0) beta(n, l) = (hi - psi(n, l)) * Mn / in;
          if (out > 0.0) {
            double b = (psi(n, l) - lo) * Mn / out;
            if (isParent_[l]) {
              b = std::min(b, std::max(0.0, A * q0(n, l) - outC[static_cast<size_t>(o) * nl + il])
                                  / out);
            }
            beta(n, nq_ + l) = b;
          }
        }
      }
      std::vector<int> lev(Lg);
      for (const int l : Lg) lev.push_back(nq_ + l);
      exchangeLevels(mesh_, betaf, lev);
    }

    // 4. limited corrective fluxes, update
    {
      ScopedTimer st(timers(), "mpdata: update");
#pragma omp parallel for schedule(static)
      for (idx_t o = 0; o < nOwned; ++o) {
        const idx_t n = owned[o];
        if (mesh_.tmask(n) < 0.5) continue;
        const double A = mesh_.areaT(n);
        for (int il = 0; il < nl; ++il) {
          const int l = Lg[il];
          if (!isActive(o, l)) continue;
          double dX = 0.0;
          for (int f = 0; f < 4; ++f) {
            const double F = F3[(static_cast<size_t>(o) * nl + il) * 4 + f];
            if (F == 0.0) continue;
            const FaceGeometry & fg = geo[4 * o + f];
            // a flux L -> R lowers L and raises R
            const double c = F > 0.0
                                 ? std::min(1.0, std::min(beta(fg.L, nq_ + l), beta(fg.R, l)))
                                 : std::min(1.0, std::min(beta(fg.L, l), beta(fg.R, nq_ + l)));
            const double Fl = F * c;
            dX -= sgn[f] * Fl;
            if (isParent_[l]) pflux(o, f, l) += Fl;
          }
          q(n, l) = (X[static_cast<size_t>(o) * nl + il] + dX) / A;
        }
      }
    }

    // the parents' new values on the halo (contents of the next generation's ratios)
    std::vector<int> parents;
    for (const int l : Lg) {
      if (isParent_[l]) parents.push_back(l);
    }
    exchangeLevels(mesh_, qf, parents);
  }
}

}  // namespace icemodel
