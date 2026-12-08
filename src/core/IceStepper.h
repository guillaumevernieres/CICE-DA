#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "atlas/field.h"

#include "util/Calendar.h"
#include "state/Diagnostics.h"
#include "dynamics/Dynamics.h"
#include "forcing/Forcing.h"
#include "IceConfig.h"
#include "grid/IceMesh.h"
#include "state/IceState.h"
#include "column/IcepackColumns.h"
#include "transport/Transport.h"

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
  /// Parts of a substep, for the split of the tangent linear: dynamics is the recorded
  /// velocities and the transport; physics is the column physics (forcing, ridging with the
  /// recorded strain rates, thermodynamics, radiation; ridging first, so that it closes the area
  /// a whole model step of transport piled up). The split model step is the dynamics part over
  /// the step, then the physics part over the step. Both parts need frozen velocities
  /// (VelocityMode::replay).
  enum class Part { all, physics, dynamics };

  /// Advance from t0 over length seconds (a whole number of substeps); the state's halo is up
  /// to date at the end
  void step(IceState &, Time t0, double length, Part part = Part::all);
  /// One substep: reads and updates the owned nodes (the halo is not updated)
  void substep(IceState &, Time t, Part part = Part::all);

  /// Ridging alone with zero strain rates (owned nodes, then the halo): it closes the area above
  /// 1 that a displacement piled up, as after the transport of a step. Needs active columns.
  void closePack(IceState &);

  Budget budget(const IceState &) const;
  const IcepackColumns & columns() const { return *columns_; }
  /// T-point dynamics fields of the last substep (divu, shear, strength, ...)
  const atlas::FieldSet & dynamicsFields() const { return dynFields_; }
  int lastTransportSubsteps() const { return lastNsub_; }

  /// Velocities of the dynamics: prognostic (the momentum equation, the default), record (as
  /// prognostic, and every substep's result is kept: velocities, iceumask, ocean stress, strain
  /// rates), or replay (frozen velocities: the recorded results are used instead of the momentum
  /// equation, so that transport and ridging follow the recorded trajectory's velocities and
  /// strain rates). Used by the perturbation experiments of the tangent linear.
  enum class VelocityMode { prognostic, record, replay };
  void setVelocityMode(VelocityMode m) { velocityMode_ = m; }
  VelocityMode velocityMode() const { return velocityMode_; }
  void clearRecord() { record_.clear(); }
  /// The recorded velocities of the substep starting at t into the state (uvel, vvel,
  /// iceumask, all nodes), for the tangent linear's trajectory; false if none were recorded
  bool recordedVelocities(Time t, IceState &) const;

  /// The forcing of the last substep (on the nodes)
  const atlas::FieldSet & forcingFields() const { return forcingFields_; }

 private:
  const IceMesh & mesh_;
  IceConfig config_;
  std::unique_ptr<IcepackColumns> columns_;
  std::unique_ptr<Forcing> forcing_;
  std::unique_ptr<Dynamics> dynamics_;
  std::unique_ptr<Transport> transport_;
  atlas::FieldSet forcingFields_;
  atlas::FieldSet dynFields_;
  /// forcing at t, with the state's ice area for the options that need it
  void evaluateForcing(const IceState &, Time t);

  VelocityMode velocityMode_ = VelocityMode::prognostic;
  /// substep start time -> recorded fields (all nodes), in the order of recordedState/Dyn
  std::map<Time, std::vector<std::vector<double>>> record_;
  void recordDynamics(const IceState &, Time t);
  void replayDynamics(IceState &, Time t, bool velocitiesOnly = false);

  PhysicalConstants constants_;
  atlas::Field aice_;  // total ice area on the nodes (forcing options)
  int lastNsub_ = 0;
};

}  // namespace icemodel
