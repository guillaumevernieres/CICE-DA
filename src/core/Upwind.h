#pragma once

#include <string>
#include <vector>

#include "IceConfig.h"
#include "Transport.h"

namespace icemodel {

/// First-order upwind transport on the T-T faces of the B grid.
///
/// Conserved quantities, per category: aicen, vicen, vsnon, and every Icepack tracer times its
/// base (ice area, ice volume or snow volume) and the tracers it is carried on (e.g. pond depth
/// x pond area x level-ice area x ice area). The normal velocity of a face is the mean of its two
/// corner U points; the face length is the great-circle length between them.
/// The flux of a face is computed identically by the cells on both sides (bit-for-bit opposite),
/// so the global sums are conserved to round-off and the result does not depend on the
/// decomposition. Substeps keep the outflow of every cell below maxCourant of its content.
class Upwind : public Transport {
 public:
  Upwind(const IceMesh &, const IceDims &, const std::vector<TracerInfo> &,
         const TransportConfig &, double puny);
  int step(IceState &, double dt) const override;

  /// Number of conserved quantities per node
  int nQuantities() const { return nq_; }

 private:
  void toConserved(const IceState &, atlas::Field & q) const;
  void fromConserved(const atlas::Field & q, IceState &) const;

  const IceMesh & mesh_;
  IceDims dims_;
  std::vector<TracerInfo> tracers_;
  TransportConfig config_;
  double puny_;
  int nq_ = 0;
};

}  // namespace icemodel
