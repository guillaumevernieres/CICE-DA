#pragma once

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

#include "atlas/field.h"
#include "atlas/functionspace/NodeColumns.h"
#include "eckit/mpi/Comm.h"

namespace icemodel {

using idx_t = atlas::idx_t;
using gidx_t = atlas::gidx_t;

/// The ice model's view of the MOM6 tripolar grid, on the nodes of an atlas NodeColumns.
///
/// Nodes are T points; node global index g is the (i, j) of the MOM6 grid: g - 1 = j * ni + i.
/// The velocity points are CICE's B-grid U points: U(i, j) is the NE corner of T(i, j), i.e.
/// the quad whose SW node is (i, j). A U field is stored on the node of its SW corner
/// ("canonical" node), so the quad halo exchange is the node halo exchange.
///
/// Tripole fold (northern row j = nj - 1): the row above, T(i, nj), is T(ni - 1 - i, nj - 1)
/// rotated by 180 degrees. On the fold row, U(i) for 2 (i + 1) < ni (left half) is stored at its
/// own node; U(i) of the right half is -U(ni - 2 - i) (stored at the left twin's node, the
/// right-half node holding a copy for output only); U(ni/2 - 1) and U(ni - 1) map onto
/// themselves and are zero.
///
/// The mesh is built from a read-only view of the function space's mesh (lon/lat, global index,
/// ghost flag): it never modifies the mesh.
class IceMesh {
 public:
  /// Corners of a T cell, in CICE's order (stress*_1.._4)
  enum Corner { NE = 0, NW = 1, SW = 2, SE = 3 };

  /// Where the value of a U point lives: node (or -1 if the point is land or a fold seam point)
  /// and the sign to apply (-1 for a right-half fold point).
  struct URef {
    idx_t node = -1;
    double sign = 0.0;
  };

  /// One of the four T cells around a U point: its node, the corner of that cell at the U point,
  /// and the sign of vectors computed in that cell's frame (-1 across the fold).
  struct UCell {
    idx_t node = -1;
    int corner = 0;
    double sign = 0.0;
  };

  struct Grid {
    int ni = 0;
    int nj = 0;
    bool fold = true;
  };

  /// fs: the nodes; areaT, dxT, dyT (m^2, m) and wet (1 ocean, 0 land) for every node of fs.
  /// The model's global index of a node is j * ni + i + 1. Without flatIndex, fs' global indices
  /// must be those; with it, fs' global index g is the g-th active point (a compact numbering,
  /// as atlas' gather needs) and flatIndex[g - 1] = j * ni + i.
  IceMesh(const atlas::functionspace::NodeColumns & fs, const Grid & grid,
          const std::vector<double> & areaT, const std::vector<double> & dxT,
          const std::vector<double> & dyT, const std::vector<double> & wet,
          double omega = 7.292e-5, double earthRadius = 6371229.0,
          const std::vector<long> * flatIndex = nullptr);

  // --- sizes, ownership ---
  idx_t nNodes() const { return nNodes_; }
  idx_t nOwnedNodes() const { return static_cast<idx_t>(owned_.size()); }
  const std::vector<idx_t> & ownedNodes() const { return owned_; }
  bool isOwned(idx_t n) const { return ghost_[n] == 0; }
  const Grid & grid() const { return grid_; }
  int iIndex(idx_t n) const { return ij_[2 * n]; }
  int jIndex(idx_t n) const { return ij_[2 * n + 1]; }
  gidx_t globalIndex(idx_t n) const { return gidx_[n]; }
  /// globalIndex of every node (j * ni + i + 1, not necessarily the function space's)
  const std::vector<gidx_t> & globalIndices() const { return gidx_; }
  /// Local node of T(i, j) (i periodic, j in [0, nj)), -1 if not on this task
  idx_t node(int i, int j) const;

  // --- stencils ---
  /// T(i + di, j + dj) for di, dj in {-1, 0, 1} (fold applied), -1 if absent
  idx_t nbr(idx_t n, int di, int dj) const { return nbr_[9 * n + 3 * (dj + 1) + di + 1]; }
  /// true if that neighbour is reached across the fold (frame rotated by 180 degrees)
  bool nbrFlip(idx_t n, int di, int dj) const { return nbrFlip_[9 * n + 3 * (dj + 1) + di + 1]; }
  /// U point at corner c of T(n)
  const URef & corner(idx_t n, int c) const { return corner_[4 * n + c]; }
  /// The U point U(i, j) (i periodic; any j), resolved to its canonical node and sign
  URef uPoint(int i, int j) const;
  /// The four T cells around the canonical U point stored at node n
  const std::array<UCell, 4> & uCells(idx_t n) const { return uCells_[n]; }
  /// true if node n stores a U point (its own U(i, j))
  bool uCanonical(idx_t n) const { return uCanonical_[n]; }

  // --- masks and metrics (node arrays) ---
  double tmask(idx_t n) const { return tmask_[n]; }
  /// U point of node n is ocean (all four T cells wet); 0 for non-canonical nodes
  double umask(idx_t n) const { return umask_[n]; }
  double areaT(idx_t n) const { return areaT_[n]; }
  double dxT(idx_t n) const { return dxT_[n]; }
  double dyT(idx_t n) const { return dyT_[n]; }
  /// Lengths (m) of the north, south, east and west faces of T(n) (great circles between the
  /// corner U points)
  double HTN(idx_t n) const { return HT_[4 * n + 0]; }
  double HTS(idx_t n) const { return HT_[4 * n + 1]; }
  double HTE(idx_t n) const { return HT_[4 * n + 2]; }
  double HTW(idx_t n) const { return HT_[4 * n + 3]; }
  /// U-cell area (quarter of the four T cells around the U point), at the canonical node
  double uarea(idx_t n) const { return uarea_[n]; }
  /// Coriolis parameter at the U point of the canonical node
  double fcorU(idx_t n) const { return fcorU_[n]; }
  double latU(idx_t n) const { return latU_[n]; }
  double lonU(idx_t n) const { return lonU_[n]; }
  double lon(idx_t n) const { return lon_[n]; }
  double lat(idx_t n) const { return lat_[n]; }

  // --- fields and parallel ---
  const atlas::functionspace::NodeColumns & functionSpace() const { return fs_; }
  atlas::Field createField(const std::string & name, int levels = 1) const;
  void haloExchange(atlas::FieldSet &) const;
  void haloExchange(atlas::Field &) const;
  /// Adjoint of haloExchange: the halo values are added to their owners' and the halo is set to
  /// zero (tangent linear and adjoint code)
  void adjointHaloExchange(atlas::Field &) const;
  const eckit::mpi::Comm & comm() const;

  /// Copy the canonical value of every right-half fold U point to its own node (with the sign
  /// flip for a vector component, without for a scalar), so that a U field can be written in
  /// CICE's layout. All levels of the field.
  void fillFoldTwins(atlas::Field & u, bool vector = true) const;

  /// Number of quads of the source mesh (owned and halo) and how many touch the fold row;
  /// for the M0 checks of the i-JEDI mesh.
  struct QuadReport {
    idx_t nQuads = 0;
    idx_t nFoldQuads = 0;
    idx_t nHaloQuads = 0;
    idx_t nHaloFoldQuads = 0;
    idx_t nQuadSWMismatch = 0;  // quads whose SW node is not where (i, j) arithmetic puts it
  };
  QuadReport checkQuads() const;

  /// Stencil completeness on this task: every owned wet T node must have its eight neighbours,
  /// the nodes of its four corner U points and, for its own U point when wet, the four T cells.
  struct StencilReport {
    idx_t nOwnedWet = 0;
    idx_t missingNeighbours = 0;
    /// Absent neighbours across the fold. i-JEDI's land fringe is built in (i, j) without the
    /// fold, so a fold partner that is land farther than the fringe from any ocean in (i, j) is
    /// not a node: it is land, and is treated as land.
    idx_t missingAcrossFold = 0;
    idx_t missingCorners = 0;
    idx_t missingUCells = 0;
    idx_t foldNodes = 0;       // owned wet nodes on the fold row
    idx_t foldNeighbours = 0;  // neighbours reached across the fold
    std::string firstMissing;  // (i, j) -> (di, dj) of the first missing neighbours
  };
  StencilReport checkStencils() const;

 private:
  void buildStencils();
  void buildMetrics(double omega, double earthRadius);
  std::array<double, 3> uPosition(int iu, int ju, bool & ok) const;

  atlas::functionspace::NodeColumns fs_;
  Grid grid_;
  idx_t nNodes_ = 0;
  std::vector<gidx_t> gidx_;
  std::vector<int> ghost_;
  std::vector<idx_t> owned_;
  std::vector<int> ij_;
  std::unordered_map<gidx_t, idx_t> local_;
  std::vector<double> lon_, lat_;
  std::vector<std::array<double, 3>> xyz_;

  std::vector<idx_t> nbr_;
  std::vector<char> nbrFlip_;
  std::vector<URef> corner_;
  std::vector<std::array<UCell, 4>> uCells_;
  std::vector<char> uCanonical_;

  std::vector<double> tmask_, umask_, areaT_, dxT_, dyT_, HT_, uarea_, fcorU_, latU_, lonU_;
};

}  // namespace icemodel
