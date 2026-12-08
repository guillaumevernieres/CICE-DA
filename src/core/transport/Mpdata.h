#pragma once

#include <vector>

#include "transport/Upwind.h"

namespace icemodel {

/// MPDATA transport (Smolarkiewicz 1984; Smolarkiewicz and Margolin 1998): an upwind pass, then
/// one corrective upwind pass with the antidiffusive pseudo-velocity of the first pass's
/// truncation error, including the cross terms, made non-oscillatory by flux-corrected
/// limiting (Smolarkiewicz and Grabowski 1990). On the same T-T faces as Upwind.
///
/// The quantities are those of Upwind, transported in a hierarchy that keeps every ratio
/// bounded, as CICE's remapping keeps thickness and tracers bounded:
///   - the ice area of each category is transported by the velocity (fluxes: upwind pass and
///     limited corrective pass);
///   - every other quantity is the product of a mixing ratio psi and a "parent" quantity: ice and
///     snow volume (thickness and snow depth on the ice area), a tracer on its base and strata
///     (e.g. enthalpy on ice volume, pond depth on pond area). The ratio is transported in the
///     parent's mass fluxes: upwind with the parent's total flux, which keeps psi a convex
///     combination of its neighbours' values (the parents' limiter keeps every cell's outflow
///     below its content), then its own limited corrective pass in density form (pseudo mass
///     fluxes from the parent's total flux and content).
/// Every flux is computed identically by the two cells of its face (bit-for-bit opposite,
/// across the tripole fold as well), so the totals are conserved to round-off and the result
/// does not depend on the decomposition.
class Mpdata : public Upwind {
 public:
  Mpdata(const IceMesh &, const IceDims &, const std::vector<TracerInfo> &,
         const TransportConfig &, double puny);
  int step(IceState &, double dt) const override;

 private:
  /// A face of an owned cell over one substep: cells L (west / south) and R (east / north),
  /// their areas, the transport L -> R (m^2, zero for a closed face), the transverse Courant
  /// number, and the cells of the cross-derivative term
  struct FaceGeometry {
    idx_t L = -1, R = -1;
    double AL = 0.0, AR = 0.0, phi = 0.0, T = 0.0;
    idx_t a1 = -1, a2 = -1, b1 = -1, b2 = -1;
  };
  /// One transport substep of the conserved quantities q (halo up to date on entry; owned
  /// nodes on exit, plus the halo of the parent quantities)
  void substep(const Faces &, const std::vector<FaceGeometry> &, atlas::Field & q) const;

  std::vector<int> parent_;                   // per quantity: parent quantity, -1 for area
  std::vector<std::vector<int>> generations_;  // quantities by depth in the hierarchy
  std::vector<char> isParent_;
  std::vector<int> parentSlot_;  // per quantity: its index among the parents, -1 if none
  int nParents_ = 0;
};

}  // namespace icemodel
