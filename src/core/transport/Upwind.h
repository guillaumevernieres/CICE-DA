#pragma once

#include <array>
#include <string>
#include <vector>

#include "IceConfig.h"
#include "transport/Transport.h"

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

  /// Displace the ice by (du, dv) metres, given at the U points like uvel and vvel (halo up to
  /// date): the transport over a pseudo-time of 1 s with the velocity (du, dv) m/s. Every
  /// conserved quantity moves with its column, so a cell that receives ice gets the tracers of
  /// its donors. The velocities of the state are not used. Returns the number of substeps.
  int displace(IceState &, const atlas::Field & du, const atlas::Field & dv) const;

  /// Number of conserved quantities per node
  int nQuantities() const { return nq_; }

 protected:
  /// Faces of a T cell, in the order of the face arrays: east, west, north, south
  enum Face { E = 0, W = 1, N = 2, S = 3 };
  /// Face transport coefficients (m^2/s) of the owned cells, positive eastward / northward
  /// (zero for a face with a land or absent neighbour), the neighbours across the faces, and
  /// the largest outflow fraction of a cell over dt (all tasks).
  struct Faces {
    std::vector<std::array<double, 4>> cf;
    std::vector<std::array<idx_t, 4>> nb;
    double maxFrac = 0.0;
  };
  Faces faces(const IceState &, double dt) const;
  /// The same from any velocities at the U points (linear in them, except maxFrac)
  Faces faces(const atlas::Field & u, const atlas::Field & v, double dt) const;
  /// Whether the face between the cell n and its neighbour nb is open (ocean on both sides); a
  /// closed face has a zero coefficient whatever the velocities
  bool openFace(idx_t n, idx_t nb) const;
  /// The transport of the state over dt with the face coefficients fc (halo up to date). With
  /// record, the conserved quantities at the start of every substep (halo up to date) are
  /// appended to it.
  int advance(IceState &, const Faces & fc, double dt,
              std::vector<atlas::Field> * record = nullptr) const;
  /// Conserved quantities of the owned nodes (the halo is not set)
  void toConserved(const IceState &, atlas::Field & q) const;
  /// State of the owned nodes from the conserved quantities
  void fromConserved(const atlas::Field & q, IceState &) const;
  /// Index (in the conserved quantities of one category) of the quantity a tracer's conserved
  /// value is the product of the tracer with: its base (0 ice area, 1 ice volume, 2 snow
  /// volume) times its strata, which is itself a conserved quantity
  int parentQuantity(size_t tracer) const;

  const IceMesh & mesh_;
  IceDims dims_;
  std::vector<TracerInfo> tracers_;
  std::vector<std::vector<size_t>> strata_;  // per tracer: positions in tracers_ of its strata
  TransportConfig config_;
  double puny_;
  int nq_ = 0;
  int nqc_ = 0;  // conserved quantities per category
};

}  // namespace icemodel
