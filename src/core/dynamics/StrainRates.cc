#include "dynamics/StrainRates.h"

namespace icemodel {

CellKinematics::CellKinematics(const IceMesh & mesh, idx_t n) {
  const double hN = mesh.HTN(n), hS = mesh.HTS(n), hE = mesh.HTE(n), hW = mesh.HTW(n);
  const double area = mesh.dxT(n) * mesh.dyT(n);
  for (int k = 0; k < 4; ++k) {
    for (int m = 0; m < 4; ++m) {
      cx_[k][m] = 0.0;
      cy_[k][m] = 0.0;
    }
  }
  valid_ = hN > 0.0 && hS > 0.0 && hE > 0.0 && hW > 0.0 && area > 0.0;
  if (!valid_) return;
  using C = IceMesh::Corner;
  // d/dx: north corners along the north face (NW -> NE), south corners along the south face
  for (const int k : {C::NE, C::NW}) {
    cx_[k][C::NE] = 1.0 / hN;
    cx_[k][C::NW] = -1.0 / hN;
  }
  for (const int k : {C::SE, C::SW}) {
    cx_[k][C::SE] = 1.0 / hS;
    cx_[k][C::SW] = -1.0 / hS;
  }
  // d/dy: east corners along the east face (SE -> NE), west corners along the west face
  for (const int k : {C::NE, C::SE}) {
    cy_[k][C::NE] = 1.0 / hE;
    cy_[k][C::SE] = -1.0 / hE;
  }
  for (const int k : {C::NW, C::SW}) {
    cy_[k][C::NW] = 1.0 / hW;
    cy_[k][C::SW] = -1.0 / hW;
  }
  k1_ = (hN - hS) / area;
  k2_ = (hE - hW) / area;
  quarterArea_ = 0.25 * mesh.areaT(n);
}

void CellKinematics::strain(const double u[4], const double v[4], double D[4], double T[4],
                            double S[4]) const {
  for (int k = 0; k < 4; ++k) {
    double dudx = 0.0, dudy = 0.0, dvdx = 0.0, dvdy = 0.0;
    for (int m = 0; m < 4; ++m) {
      dudx += cx_[k][m] * u[m];
      dudy += cy_[k][m] * u[m];
      dvdx += cx_[k][m] * v[m];
      dvdy += cy_[k][m] * v[m];
    }
    D[k] = dudx + dvdy + k1_ * v[k] + k2_ * u[k];
    T[k] = dudx - dvdy + k1_ * v[k] - k2_ * u[k];
    S[k] = dvdx + dudy - k2_ * v[k] - k1_ * u[k];
  }
}

void CellKinematics::forces(const double sp[4], const double sm[4], const double s12[4],
                            double fx[4], double fy[4]) const {
  for (int m = 0; m < 4; ++m) {
    fx[m] = 0.0;
    fy[m] = 0.0;
  }
  for (int k = 0; k < 4; ++k) {
    const double hp = 0.5 * sp[k];
    const double hm = 0.5 * sm[k];
    const double s = s12[k];
    for (int m = 0; m < 4; ++m) {
      // derivatives of D, T, S at corner k with respect to u_m and v_m
      const double dD_du = cx_[k][m] + (k == m ? k2_ : 0.0);
      const double dD_dv = cy_[k][m] + (k == m ? k1_ : 0.0);
      const double dT_du = cx_[k][m] - (k == m ? k2_ : 0.0);
      const double dT_dv = -cy_[k][m] + (k == m ? k1_ : 0.0);
      const double dS_du = cy_[k][m] - (k == m ? k1_ : 0.0);
      const double dS_dv = cx_[k][m] - (k == m ? k2_ : 0.0);
      fx[m] -= quarterArea_ * (hp * dD_du + hm * dT_du + s * dS_du);
      fy[m] -= quarterArea_ * (hp * dD_dv + hm * dT_dv + s * dS_dv);
    }
  }
}

}  // namespace icemodel
