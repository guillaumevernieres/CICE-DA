#include "tangent/ColumnPhysicsTL.h"

#include <cstddef>

#include "atlas/array.h"

extern "C" {
void icb_tape_reset(int nsteps, int ncol);
void icb_tape_start(int k);
void icb_tape_stop();
void icb_tape_size(int k, long * nrec, long * bytes);
void icb_tl_step(int k, int adjoint, int ncol, double * da, double * dv, double * dvs,
                 double * dtrcrn);
}

namespace icemodel {

ColumnPhysicsTL::ColumnPhysicsTL(const IceMesh & mesh, const IcepackColumns & columns,
                                 const IceDims & dims)
    : mesh_(mesh), columns_(columns), dims_(dims) {}

void ColumnPhysicsTL::reset(int nsteps) const {
  icb_tape_reset(nsteps, static_cast<int>(columns_.nColumns()));
}

void ColumnPhysicsTL::start(int k) const { icb_tape_start(k); }

void ColumnPhysicsTL::stop() const { icb_tape_stop(); }

long ColumnPhysicsTL::records(int k, long * bytes) const {
  long n = 0, b = 0;
  icb_tape_size(k, &n, &b);
  if (bytes) *bytes = b;
  return n;
}

void ColumnPhysicsTL::apply(int k, IceState & dx, bool adjoint) const {
  const int ncat = dims_.ncat;
  const int ntrcr = columns_.ntrcr();
  const int ncol = static_cast<int>(columns_.nColumns());
  const auto & owned = mesh_.ownedNodes();
  const auto & tracers = columns_.tracers();
  std::vector<double> da(static_cast<size_t>(ncat) * ncol), dv(da.size()), dvs(da.size());
  std::vector<double> dt(static_cast<size_t>(ntrcr) * ncat * ncol, 0.0);
  auto a = atlas::array::make_view<double, 2>(dx.field("aicen"));
  auto v = atlas::array::make_view<double, 2>(dx.field("vicen"));
  auto s = atlas::array::make_view<double, 2>(dx.field("vsnon"));
  std::vector<atlas::array::ArrayView<double, 2>> tv;
  for (const auto & t : tracers) tv.push_back(atlas::array::make_view<double, 2>(dx.field(t.field)));
  for (int c = 0; c < ncol; ++c) {
    const idx_t n = owned[c];
    for (int j = 0; j < ncat; ++j) {
      const size_t cj = static_cast<size_t>(c) * ncat + j;
      da[cj] = a(n, j);
      dv[cj] = v(n, j);
      dvs[cj] = s(n, j);
      for (size_t t = 0; t < tracers.size(); ++t) {
        const auto & ti = tracers[t];
        dt[cj * ntrcr + ti.index - 1] = tv[t](n, j * ti.nlayers + ti.layer);
      }
    }
  }
  icb_tl_step(k, adjoint ? 1 : 0, ncol, da.data(), dv.data(), dvs.data(), dt.data());
  for (int c = 0; c < ncol; ++c) {
    const idx_t n = owned[c];
    for (int j = 0; j < ncat; ++j) {
      const size_t cj = static_cast<size_t>(c) * ncat + j;
      a(n, j) = da[cj];
      v(n, j) = dv[cj];
      s(n, j) = dvs[cj];
      for (size_t t = 0; t < tracers.size(); ++t) {
        const auto & ti = tracers[t];
        tv[t](n, j * ti.nlayers + ti.layer) = dt[cj * ntrcr + ti.index - 1];
      }
    }
  }
}

}  // namespace icemodel
