#include "grid/IceMesh.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "atlas/array.h"
#include "atlas/mesh.h"
#include "atlas/mesh/Elements.h"
#include "atlas/mesh/HybridElements.h"
#include "atlas/mesh/Nodes.h"
#include "atlas/parallel/mpi/mpi.h"
#include "eckit/exception/Exceptions.h"

namespace icemodel {

namespace {
constexpr double kDegToRad = M_PI / 180.0;

std::array<double, 3> toXYZ(double lonDeg, double latDeg) {
  const double lo = lonDeg * kDegToRad;
  const double la = latDeg * kDegToRad;
  return {std::cos(la) * std::cos(lo), std::cos(la) * std::sin(lo), std::sin(la)};
}

// Great-circle distance on the unit sphere from the chord: symmetric in its arguments, bit for
// bit (the chord length is), so a face shared by two cells has one length.
double arc(const std::array<double, 3> & a, const std::array<double, 3> & b) {
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  const double chord = std::sqrt(dx * dx + dy * dy + dz * dz);
  return 2.0 * std::asin(std::min(1.0, 0.5 * chord));
}
}  // namespace

// -------------------------------------------------------------------------------------------------
IceMesh::IceMesh(const atlas::functionspace::NodeColumns & fs, const Grid & grid,
                 const std::vector<double> & areaT, const std::vector<double> & dxT,
                 const std::vector<double> & dyT, const std::vector<double> & wet,
                 double omega, double earthRadius, const std::vector<long> * flatIndex)
    : fs_(fs), grid_(grid) {
  if (grid_.fold && grid_.ni % 2 != 0) {
    throw eckit::BadParameter("IceMesh: a tripole grid needs an even ni", Here());
  }
  const auto & nodes = fs_.mesh().nodes();
  nNodes_ = fs_.size();
  const auto gidxView = atlas::array::make_view<gidx_t, 1>(nodes.global_index());
  const auto ghostView = atlas::array::make_view<int, 1>(nodes.ghost());
  const auto lonlat = atlas::array::make_view<double, 2>(nodes.lonlat());
  if (static_cast<idx_t>(areaT.size()) != nNodes_ || static_cast<idx_t>(wet.size()) != nNodes_) {
    throw eckit::BadParameter("IceMesh: metric arrays do not match the function space", Here());
  }

  gidx_.resize(nNodes_);
  ghost_.resize(nNodes_);
  ij_.resize(2 * nNodes_);
  lon_.resize(nNodes_);
  lat_.resize(nNodes_);
  xyz_.resize(nNodes_);
  local_.reserve(2 * nNodes_);
  for (idx_t n = 0; n < nNodes_; ++n) {
    gidx_[n] = flatIndex == nullptr ? gidxView(n) : (*flatIndex).at(gidxView(n) - 1) + 1;
    ghost_[n] = ghostView(n);
    const gidx_t g = gidx_[n] - 1;
    ij_[2 * n] = static_cast<int>(g % grid_.ni);
    ij_[2 * n + 1] = static_cast<int>(g / grid_.ni);
    lon_[n] = lonlat(n, 0);
    lat_[n] = lonlat(n, 1);
    xyz_[n] = toXYZ(lon_[n], lat_[n]);
    if (!local_.emplace(gidx_[n], n).second) {
      // A node may appear twice only if atlas duplicated it; keep the owned copy
      if (ghost_[n] == 0) local_[gidx_[n]] = n;
    }
    if (ghost_[n] == 0) owned_.push_back(n);
  }

  tmask_.assign(wet.begin(), wet.end());
  areaT_.assign(areaT.begin(), areaT.end());
  dxT_.assign(dxT.begin(), dxT.end());
  dyT_.assign(dyT.begin(), dyT.end());

  buildStencils();
  buildMetrics(omega, earthRadius);
}

// -------------------------------------------------------------------------------------------------
idx_t IceMesh::node(int i, int j) const {
  if (j < 0 || j >= grid_.nj) return -1;
  i = ((i % grid_.ni) + grid_.ni) % grid_.ni;
  const auto it = local_.find(static_cast<gidx_t>(j) * grid_.ni + i + 1);
  return it == local_.end() ? -1 : it->second;
}

// -------------------------------------------------------------------------------------------------
IceMesh::URef IceMesh::uPoint(int iu, int ju) const {
  const int ni = grid_.ni;
  const int nj = grid_.nj;
  iu = ((iu % ni) + ni) % ni;
  URef r;
  if (ju < 0) return r;
  if (!grid_.fold) {
    if (ju > nj - 2) return r;  // northern boundary: land
    r.node = node(iu, ju);
    r.sign = r.node >= 0 ? 1.0 : 0.0;
    return r;
  }
  if (ju <= nj - 2) {
    r.node = node(iu, ju);
    r.sign = r.node >= 0 ? 1.0 : 0.0;
  } else if (ju == nj - 1) {
    if (2 * (iu + 1) < ni) {
      r.node = node(iu, ju);
      r.sign = r.node >= 0 ? 1.0 : 0.0;
    } else if (iu == ni / 2 - 1 || iu == ni - 1) {
      // fold seam points mapped onto themselves: zero
    } else {
      r.node = node(ni - 2 - iu, ju);
      r.sign = r.node >= 0 ? -1.0 : 0.0;
    }
  } else if (ju == nj) {
    // corner of a ghost-row cell: U(i, nj) = -U(ni - 2 - i, nj - 2)
    r = uPoint(ni - 2 - iu, nj - 2);
    r.sign = -r.sign;
  }
  return r;
}

// -------------------------------------------------------------------------------------------------
void IceMesh::buildStencils() {
  const int ni = grid_.ni;
  const int nj = grid_.nj;
  nbr_.assign(9 * nNodes_, -1);
  nbrFlip_.assign(9 * nNodes_, 0);
  corner_.assign(4 * nNodes_, URef());
  uCells_.assign(nNodes_, std::array<UCell, 4>());
  uCanonical_.assign(nNodes_, 0);

  for (idx_t n = 0; n < nNodes_; ++n) {
    const int i = iIndex(n);
    const int j = jIndex(n);
    for (int dj = -1; dj <= 1; ++dj) {
      for (int di = -1; di <= 1; ++di) {
        const int k = 9 * n + 3 * (dj + 1) + di + 1;
        const int ii = ((i + di) % ni + ni) % ni;
        const int jj = j + dj;
        if (jj < 0) continue;
        if (jj < nj) {
          nbr_[k] = node(ii, jj);
        } else if (grid_.fold) {
          nbr_[k] = node(ni - 1 - ii, nj - 1);
          nbrFlip_[k] = 1;
        }
      }
    }
    // corners: NE = U(i, j), NW = U(i - 1, j), SW = U(i - 1, j - 1), SE = U(i, j - 1)
    corner_[4 * n + NE] = uPoint(i, j);
    corner_[4 * n + NW] = uPoint(i - 1, j);
    corner_[4 * n + SW] = uPoint(i - 1, j - 1);
    corner_[4 * n + SE] = uPoint(i, j - 1);

    const URef self = uPoint(i, j);
    uCanonical_[n] = (self.node == n && self.sign > 0.0) ? 1 : 0;
    if (uCanonical_[n]) {
      // the four T cells around U(i, j): T(i, j) at its NE corner, T(i + 1, j) at NW,
      // T(i, j + 1) at SE, T(i + 1, j + 1) at SW
      const int off[4][3] = {{0, 0, NE}, {1, 0, NW}, {0, 1, SE}, {1, 1, SW}};
      for (int c = 0; c < 4; ++c) {
        UCell uc;
        uc.node = nbr(n, off[c][0], off[c][1]);
        const bool flip = nbrFlip(n, off[c][0], off[c][1]);
        uc.corner = flip ? (off[c][2] + 2) % 4 : off[c][2];
        uc.sign = uc.node >= 0 ? (flip ? -1.0 : 1.0) : 0.0;
        uCells_[n][c] = uc;
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Position of U(iu, ju): normalised mean of the four surrounding T points, summed in global index
// order so that the two fold twins of a seam U point get the same position bit for bit.
std::array<double, 3> IceMesh::uPosition(int iu, int ju, bool & ok) const {
  const int ni = grid_.ni;
  const int nj = grid_.nj;
  std::array<idx_t, 4> cells;
  const int off[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
  ok = true;
  for (int c = 0; c < 4; ++c) {
    int ii = ((iu + off[c][0]) % ni + ni) % ni;
    int jj = ju + off[c][1];
    if (jj >= nj && grid_.fold) {
      ii = ni - 1 - ii;
      jj = 2 * nj - 1 - jj;
    }
    cells[c] = node(ii, jj);
    if (cells[c] < 0) ok = false;
  }
  std::array<double, 3> p = {0.0, 0.0, 0.0};
  if (!ok) return p;
  std::sort(cells.begin(), cells.end(),
            [this](idx_t a, idx_t b) { return gidx_[a] < gidx_[b]; });
  for (const idx_t c : cells) {
    p[0] += xyz_[c][0];
    p[1] += xyz_[c][1];
    p[2] += xyz_[c][2];
  }
  const double r = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
  for (auto & x : p) x /= r;
  return p;
}

// -------------------------------------------------------------------------------------------------
void IceMesh::buildMetrics(double omega, double earthRadius) {
  HT_.assign(4 * nNodes_, 0.0);
  umask_.assign(nNodes_, 0.0);
  uarea_.assign(nNodes_, 0.0);
  fcorU_.assign(nNodes_, 0.0);
  latU_.assign(nNodes_, 0.0);
  lonU_.assign(nNodes_, 0.0);

  for (idx_t n = 0; n < nNodes_; ++n) {
    const int i = iIndex(n);
    const int j = jIndex(n);
    bool okNE, okNW, okSW, okSE;
    const auto pNE = uPosition(i, j, okNE);
    const auto pNW = uPosition(i - 1, j, okNW);
    const auto pSW = uPosition(i - 1, j - 1, okSW);
    const auto pSE = uPosition(i, j - 1, okSE);
    if (okNE && okNW) HT_[4 * n + 0] = earthRadius * arc(pNW, pNE);
    if (okSW && okSE) HT_[4 * n + 1] = earthRadius * arc(pSW, pSE);
    if (okSE && okNE) HT_[4 * n + 2] = earthRadius * arc(pSE, pNE);
    if (okSW && okNW) HT_[4 * n + 3] = earthRadius * arc(pSW, pNW);

    if (uCanonical_[n] && okNE) {
      latU_[n] = std::asin(std::max(-1.0, std::min(1.0, pNE[2]))) / kDegToRad;
      lonU_[n] = std::atan2(pNE[1], pNE[0]) / kDegToRad;
      fcorU_[n] = 2.0 * omega * pNE[2];
      double wet = 1.0;
      std::array<idx_t, 4> cells;
      for (int c = 0; c < 4; ++c) {
        cells[c] = uCells_[n][c].node;
        if (cells[c] < 0 || tmask_[cells[c]] < 0.5) wet = 0.0;
      }
      umask_[n] = wet;
      if (wet > 0.0) {
        std::sort(cells.begin(), cells.end(),
                  [this](idx_t a, idx_t b) { return gidx_[a] < gidx_[b]; });
        double a = 0.0;
        for (const idx_t c : cells) a += areaT_[c];
        uarea_[n] = 0.25 * a;
      }
    }
  }

  // Ghost nodes miss some neighbours: take the owner's values
  atlas::FieldSet fset;
  atlas::Field fHT = createField("HT", 4);
  atlas::Field fU = createField("umetrics", 5);
  auto vHT = atlas::array::make_view<double, 2>(fHT);
  auto vU = atlas::array::make_view<double, 2>(fU);
  for (idx_t n = 0; n < nNodes_; ++n) {
    for (int k = 0; k < 4; ++k) vHT(n, k) = HT_[4 * n + k];
    vU(n, 0) = umask_[n];
    vU(n, 1) = uarea_[n];
    vU(n, 2) = fcorU_[n];
    vU(n, 3) = latU_[n];
    vU(n, 4) = lonU_[n];
  }
  fset.add(fHT);
  fset.add(fU);
  haloExchange(fset);
  for (idx_t n = 0; n < nNodes_; ++n) {
    for (int k = 0; k < 4; ++k) HT_[4 * n + k] = vHT(n, k);
    umask_[n] = vU(n, 0);
    uarea_[n] = vU(n, 1);
    fcorU_[n] = vU(n, 2);
    latU_[n] = vU(n, 3);
    lonU_[n] = vU(n, 4);
  }
  // a halo copy of a canonical U point is canonical too; non-canonical nodes carry no U mask
  for (idx_t n = 0; n < nNodes_; ++n) {
    if (!uCanonical_[n]) umask_[n] = 0.0;
  }
}

// -------------------------------------------------------------------------------------------------
atlas::Field IceMesh::createField(const std::string & name, int levels) const {
  atlas::Field f = fs_.createField<double>(atlas::option::name(name) | atlas::option::levels(levels));
  auto v = atlas::array::make_view<double, 2>(f);
  v.assign(0.0);
  return f;
}

void IceMesh::haloExchange(atlas::FieldSet & fset) const { fs_.haloExchange(fset); }

void IceMesh::haloExchange(atlas::Field & f) const { fs_.haloExchange(f); }

void IceMesh::adjointHaloExchange(atlas::Field & f) const {
  fs_.adjointHaloExchange(f);
  // whatever atlas leaves in the halo, the adjoint of a copy into it is a zero halo
  auto v = atlas::array::make_view<double, 2>(f);
  for (idx_t n = 0; n < v.shape(0); ++n) {
    if (ghost_[n] == 0) continue;
    for (idx_t l = 0; l < v.shape(1); ++l) v(n, l) = 0.0;
  }
}

const eckit::mpi::Comm & IceMesh::comm() const { return eckit::mpi::comm(fs_.mpi_comm().c_str()); }

// -------------------------------------------------------------------------------------------------
void IceMesh::fillFoldTwins(atlas::Field & u, bool vector) const {
  if (!grid_.fold) return;
  auto v = atlas::array::make_view<double, 2>(u);
  const int nlev = v.shape(1);
  const int nj = grid_.nj;
  for (idx_t n = 0; n < nNodes_; ++n) {
    if (jIndex(n) != nj - 1 || uCanonical_[n]) continue;
    const URef r = uPoint(iIndex(n), nj - 1);
    const double sign = vector ? r.sign : (r.node >= 0 ? 1.0 : 0.0);
    for (int k = 0; k < nlev; ++k) v(n, k) = r.node >= 0 ? sign * v(r.node, k) : 0.0;
  }
}

// -------------------------------------------------------------------------------------------------
IceMesh::QuadReport IceMesh::checkQuads() const {
  QuadReport rep;
  const auto & cells = fs_.mesh().cells();
  const auto & conn = cells.node_connectivity();
  const idx_t nCells = cells.size();
  const bool hasHalo = cells.has_field("halo");
  std::vector<int> haloView(nCells, 0);
  if (hasHalo) {
    const auto hv = atlas::array::make_view<const int, 1>(cells.field("halo"));
    for (idx_t c = 0; c < nCells; ++c) haloView[c] = hv(c);
  }
  const int ni = grid_.ni;
  const int nj = grid_.nj;
  for (idx_t c = 0; c < nCells; ++c) {
    if (conn.cols(c) != 4) continue;
    ++rep.nQuads;
    const idx_t sw = conn(c, 0);
    const int i = iIndex(sw);
    const int j = jIndex(sw);
    bool fold = true;
    for (int k = 0; k < 4; ++k) fold = fold && (jIndex(conn(c, k)) == nj - 1);
    const bool halo = haloView[c] > 0;
    if (fold) ++rep.nFoldQuads;
    if (halo) ++rep.nHaloQuads;
    if (fold && halo) ++rep.nHaloFoldQuads;
    // expected corners: (i+1, j), (i+1, j+1), (i, j+1); on the fold (i+1, j), (ni-2-i, j),
    // (ni-1-i, j)
    int e[3][2];
    if (fold) {
      e[0][0] = (i + 1) % ni; e[0][1] = j;
      e[1][0] = ni - 2 - i;   e[1][1] = j;
      e[2][0] = ni - 1 - i;   e[2][1] = j;
    } else {
      e[0][0] = (i + 1) % ni; e[0][1] = j;
      e[1][0] = (i + 1) % ni; e[1][1] = j + 1;
      e[2][0] = i;            e[2][1] = j + 1;
    }
    bool ok = true;
    for (int k = 0; k < 3; ++k) {
      const idx_t m = conn(c, k + 1);
      ok = ok && iIndex(m) == e[k][0] && jIndex(m) == e[k][1];
    }
    if (!ok) ++rep.nQuadSWMismatch;
  }
  return rep;
}

// -------------------------------------------------------------------------------------------------
IceMesh::StencilReport IceMesh::checkStencils() const {
  StencilReport rep;
  for (const idx_t n : owned_) {
    if (tmask_[n] < 0.5) continue;
    ++rep.nOwnedWet;
    if (jIndex(n) == grid_.nj - 1) ++rep.foldNodes;
    for (int dj = -1; dj <= 1; ++dj) {
      for (int di = -1; di <= 1; ++di) {
        const bool acrossFold = grid_.fold && jIndex(n) + dj == grid_.nj;
        if (nbr(n, di, dj) < 0 && acrossFold) {
          ++rep.missingAcrossFold;
        } else if (nbr(n, di, dj) < 0) {
          if (rep.missingNeighbours < 4) {
            rep.firstMissing += " (" + std::to_string(iIndex(n)) + "," + std::to_string(jIndex(n))
                                + ")+(" + std::to_string(di) + "," + std::to_string(dj) + ")";
          }
          ++rep.missingNeighbours;
        }
        if (nbrFlip(n, di, dj)) ++rep.foldNeighbours;
      }
    }
    for (int c = 0; c < 4; ++c) {
      // a corner U point that is ocean must be reachable
      const URef & r = corner(n, c);
      const int di = (c == NE || c == SE) ? 0 : -1;
      const int dj = (c == NE || c == NW) ? 0 : -1;
      const URef expect = uPoint(iIndex(n) + di, jIndex(n) + dj);
      if (r.node < 0 && expect.sign != 0.0) ++rep.missingCorners;
    }
    if (uCanonical_[n] && umask_[n] > 0.5) {
      for (const auto & c : uCells_[n]) {
        if (c.node < 0) ++rep.missingUCells;
      }
    }
  }
  return rep;
}

}  // namespace icemodel
