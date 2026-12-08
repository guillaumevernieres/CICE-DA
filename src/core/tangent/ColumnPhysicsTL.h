#pragma once

#include <vector>

#include "column/IcepackColumns.h"
#include "grid/IceMesh.h"
#include "state/IceState.h"

namespace icemodel {

/// The tangent linear and adjoint of Icepack's column physics over a model step, on the branches
/// of a recorded trajectory (src/core/column/icepack_tl.F90: what is linearized so far, and how).
///
/// The tape lives in the Fortran module (one per process). reset(nsteps) starts a new one;
/// between start(k) and stop(), every thermodynamic substep the columns run records the state
/// that enters the linearized routines as model step k. apply(k, dx) is then L_k dx (or L_k' dx)
/// on an increment on the columns' mesh (owned nodes): aicen, vicen, vsnon and the tracers, in
/// the layout of IcepackColumns.
class ColumnPhysicsTL {
 public:
  ColumnPhysicsTL(const IceMesh &, const IcepackColumns &, const IceDims &);

  void reset(int nsteps) const;
  void start(int k) const;
  void stop() const;
  /// Records of step k's tape and their size (bytes, this task)
  long records(int k, long * bytes = nullptr) const;
  void apply(int k, IceState & dx, bool adjoint) const;

 private:
  const IceMesh & mesh_;
  const IcepackColumns & columns_;
  IceDims dims_;
};

}  // namespace icemodel
