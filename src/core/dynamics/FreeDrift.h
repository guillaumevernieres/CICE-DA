#pragma once

#include "dynamics/Rheology.h"

namespace icemodel {

/// Free drift: no internal stress. At each ice U point, the local momentum balance (air stress,
/// water drag with turning angle, Coriolis, tilt) is solved implicitly in the water drag and the
/// Coriolis force, with Picard iterations on the drag coefficient |u_ocn - u|.
class FreeDrift : public MomentumSolver {
 public:
  explicit FreeDrift(int iterations) : iterations_(iterations) {}
  void solve(const IceMesh &, const MomentumProblem &, IceState &) const override;

 private:
  int iterations_;
};

}  // namespace icemodel
