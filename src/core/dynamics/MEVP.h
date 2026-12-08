#pragma once

#include "dynamics/Rheology.h"

namespace icemodel {

/// Modified EVP (Kimmritz, Danilov and Losch 2015; Bouillon et al. 2013), viscous-plastic
/// rheology with an elliptical yield curve and replacement pressure, a fixed number of
/// iterations p = 1..N per dynamics step:
///   sigma^{p+1} = sigma^p + (sigma(u^p) - sigma^p) / alpha                     (T-cell corners)
///   beta (u^{p+1} - u^p) = u^n - u^{p+1} + dt/m (div sigma^{p+1} + R(u^{p+1}))   (U points)
/// The stresses (stressp = s11 + s22, stressm = s11 - s22, stress12, at the four corners of each
/// T cell, as in the CICE restart) carry over between steps.
class MEVP : public MomentumSolver {
 public:
  explicit MEVP(const DynamicsConfig & c) : config_(c) {}
  void solve(const IceMesh &, const MomentumProblem &, IceState &) const override;

 private:
  bool haloCellsComplete(const IceMesh &) const;
  DynamicsConfig config_;
  mutable bool haloChecked_ = false;
  mutable bool haloComplete_ = false;
};

}  // namespace icemodel
