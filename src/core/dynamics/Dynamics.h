#pragma once

#include <memory>

#include "atlas/field.h"

#include "IceConfig.h"
#include "grid/IceMesh.h"
#include "state/IceState.h"
#include "dynamics/Rheology.h"

namespace icemodel {

struct PhysicalConstants {
  double rhoi = 917.0;
  double rhos = 330.0;
  double rhow = 1026.0;
  double dragio = 0.00536;
  double gravit = 9.80616;
};

/// One dynamics step on the B grid: U-point forcing from the T-point fields, the momentum
/// solver (free drift or mEVP), the ice-ocean stress for the thermodynamics, and the strain
/// rates that drive ridging.
///
/// tFields (node fields, 1 level) in: aice, vice, vsno, strairxT, strairyT, uocn, vocn, ss_tltx,
/// ss_tlty, strength; out: strocnxT, strocnyT (per unit ice area, as Icepack wants them), divu,
/// shear (1/s), rdg_conv, rdg_shear (1/s).
class Dynamics {
 public:
  Dynamics(const IceMesh &, const DynamicsConfig &, const PhysicalConstants &);

  static atlas::FieldSet createFields(const IceMesh &);
  void step(IceState &, atlas::FieldSet & tFields, double dt) const;
  /// Strain-rate diagnostics of the current velocity (fills divu, shear, rdg_conv, rdg_shear)
  void deformation(const IceState &, atlas::FieldSet & tFields) const;

 private:
  const IceMesh & mesh_;
  DynamicsConfig config_;
  PhysicalConstants constants_;
  std::unique_ptr<MomentumSolver> solver_;
};

}  // namespace icemodel
