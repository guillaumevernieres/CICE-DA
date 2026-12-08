#pragma once

#include "atlas/array.h"

#include "grid/IceMesh.h"

namespace icemodel {

/// Discrete kinematics of a T cell with B-grid velocities at its four corners (NE, NW, SW, SE).
///
/// The strain rates at corner k are one-sided differences along the cell faces through that
/// corner, with the metric terms of orthogonal curvilinear coordinates:
///   D = du/dx + dv/dy + k1 v + k2 u        (divergence, e11 + e22)
///   T = du/dx - dv/dy + k1 v - k2 u        (tension,    e11 - e22)
///   S = dv/dx + du/dy - k2 v - k1 u        (shear,      2 e12)
/// with d/dx along the north (south) face for the north (south) corners, d/dy along the east
/// (west) face for the east (west) corners, k1 = (HTN - HTS)/(dxT dyT) and
/// k2 = (HTE - HTW)/(dxT dyT).
///
/// The internal force on the corner velocities is minus the gradient, with respect to those
/// velocities, of the deformation work sum_k (A/4) (sigma_p D + sigma_m T)/2 + sigma_12 S, so that
/// the discrete stress divergence is the exact adjoint of the discrete strain rates (energy
/// consistent, as in the variational B-grid discretisation of Hunke and Dukowicz 2002).
class CellKinematics {
 public:
  CellKinematics(const IceMesh & mesh, idx_t n);

  /// Strain rates (1/s) at the four corners
  void strain(const double u[4], const double v[4], double D[4], double T[4], double S[4]) const;
  /// Force (N) on the four corner velocities of stresses (N/m) at the corners
  void forces(const double sp[4], const double sm[4], const double s12[4], double fx[4],
              double fy[4]) const;
  bool valid() const { return valid_; }

 private:
  double cx_[4][4];  // d/dx at corner k: sum_m cx_[k][m] q_m
  double cy_[4][4];
  double k1_ = 0.0, k2_ = 0.0, quarterArea_ = 0.0;
  bool valid_ = false;
};

/// Corner velocities of T(n) from the U fields (canonical storage, fold signs applied)
inline void cornerVelocities(const IceMesh & mesh, idx_t n,
                             const atlas::array::ArrayView<double, 2> & u,
                             const atlas::array::ArrayView<double, 2> & v, double uc[4],
                             double vc[4]) {
  for (int k = 0; k < 4; ++k) {
    const IceMesh::URef & r = mesh.corner(n, k);
    if (r.node >= 0) {
      uc[k] = r.sign * u(r.node, 0);
      vc[k] = r.sign * v(r.node, 0);
    } else {
      uc[k] = 0.0;
      vc[k] = 0.0;
    }
  }
}

}  // namespace icemodel
