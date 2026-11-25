#pragma once

#include <memory>

#include "atlas/field.h"

#include "Calendar.h"
#include "Diagnostics.h"
#include "Dynamics.h"
#include "Forcing.h"
#include "IceConfig.h"
#include "IceMesh.h"
#include "IceState.h"
#include "IcepackColumns.h"
#include "Transport.h"

namespace icemodel {

/// One model step = n substeps of config.dt. A substep follows CICE's ice_step:
///   forcing (interpolated to the substep) -> prep_radiation, therm1, therm2 (Icepack)
///   -> dynamics (free drift or mEVP) -> transport (upwind) -> ridging (Icepack, with the
///   model's strain rates) -> radiation and albedos (Icepack).
class IceStepper {
 public:
  IceStepper(const IceMesh &, const IceConfig &, std::shared_ptr<const ForcingSource>,
             const ForcingOptions &);

  /// Columns from the state, and the radiation of the initial state (CICE init_shortwave)
  void initialize(IceState &, Time t0);
  /// Advance from t0 over length seconds (a whole number of substeps)
  void step(IceState &, Time t0, double length);
  void substep(IceState &, Time t);

  Budget budget(const IceState &) const;
  const IcepackColumns & columns() const { return *columns_; }
  /// T-point dynamics fields of the last substep (divu, shear, strength, ...)
  const atlas::FieldSet & dynamicsFields() const { return dynFields_; }
  int lastTransportSubsteps() const { return lastNsub_; }

 private:
  const IceMesh & mesh_;
  IceConfig config_;
  std::unique_ptr<IcepackColumns> columns_;
  std::unique_ptr<Forcing> forcing_;
  std::unique_ptr<Dynamics> dynamics_;
  std::unique_ptr<Transport> transport_;
  atlas::FieldSet forcingFields_;
  atlas::FieldSet dynFields_;
  PhysicalConstants constants_;
  int lastNsub_ = 0;
};

}  // namespace icemodel
