#pragma once

#include <memory>

#include "atlas/field.h"

#include "IceConfig.h"
#include "grid/IceMesh.h"
#include "state/IceState.h"

namespace icemodel {

/// Momentum balance at the U points, prepared by Dynamics (node fields, canonical U nodes):
///   umass (kg/m^2), aiu, iceMask (1 where the momentum equation is solved),
///   forcex, forcey (air stress + sea-surface tilt, N/m^2), uocn, vocn (m/s),
///   cwater (rho_w C_w aiu, kg/m^3: water drag per unit velocity difference and speed),
///   uinit, vinit (velocity at the start of the step)
/// and at the T points: strength (N/m), the halo up to date.
struct MomentumProblem {
  atlas::FieldSet fields;
  double dt = 0.0;
  double cosw = 1.0;
  double sinw = 0.0;
};

/// Solves for the velocity (and, for a rheology with memory, the stresses) of one dynamics
/// step. The velocities of the owned U points are updated, then halo-exchanged.
class MomentumSolver {
 public:
  virtual ~MomentumSolver() = default;
  virtual void solve(const IceMesh &, const MomentumProblem &, IceState &) const = 0;
};

/// Velocity of one U point from the local momentum balance, implicit in the Coriolis force and
/// the water drag (drag coefficient frozen at the previous iterate):
///   (c_m + c_w cos(theta)) u - (m f + s c_w sin(theta)) k x u = rhs
/// where c_m = (beta + 1) m / dt (mEVP; beta = 0 for free drift),
///       rhs = m/dt (beta u_p + u_n) + F_int + F_air + F_tilt + c_w R(theta) u_ocn
/// and s is the sign of f (the turning angle changes sign between hemispheres).
inline void solveLocal(double cm, double cw, double fm, double cosw, double sinw, double rx,
                       double ry, double & u, double & v) {
  const double s = fm >= 0.0 ? 1.0 : -1.0;
  const double a = cm + cw * cosw;
  const double b = fm + s * cw * sinw;
  const double det = a * a + b * b;
  u = (a * rx + b * ry) / det;
  v = (a * ry - b * rx) / det;
}

}  // namespace icemodel
