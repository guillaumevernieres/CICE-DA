#pragma once

#include <array>
#include <vector>

#include "atlas/field.h"

#include "grid/IceMesh.h"

namespace icemodel {

/// The displacement of a displacement analysis, between its two forms:
///   - the control variable: eastward and northward components (m) at the T points, the State
///     fields sea_ice_eastward_displacement and sea_ice_northward_displacement (geographic
///     components, so that a covariance on the mesh sees no change of frame at the tripole
///     fold);
///   - what Upwind::displace takes: the grid-relative components (m) at the U points, stored on
///     their canonical nodes like uvel and vvel.
/// toU is linear: the mean of the four T cells around a U point, projected on the grid
/// directions at that point (from the positions of the four cells, the directions of
/// increasing i and j); toUAD is its adjoint.
class DisplacementMap {
 public:
  explicit DisplacementMap(const IceMesh &);

  /// (du, dv) on the U points (owned and halo) from (de, dn) on the T points (owned values
  /// read; their halo is exchanged here on copies)
  void toU(const atlas::Field & de, const atlas::Field & dn, atlas::Field & du,
           atlas::Field & dv) const;
  /// (de, dn) on the owned T points (overwritten; zero halo) from (du, dv) on the U points
  /// (owned and halo, the transpose of toU's final halo exchange)
  void toUAD(const atlas::Field & du, const atlas::Field & dv, atlas::Field & de,
             atlas::Field & dn) const;

 private:
  const IceMesh & mesh_;
  /// per node (a wet canonical U point): the grid directions' east and north components,
  /// {ex.e, ex.n, ey.e, ey.n}; zero elsewhere
  std::vector<std::array<double, 4>> proj_;
};

}  // namespace icemodel
