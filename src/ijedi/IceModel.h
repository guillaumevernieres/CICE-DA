#pragma once

#include <memory>
#include <ostream>
#include <string>

#include "eckit/config/LocalConfiguration.h"
#include "oops/base/Variables.h"
#include "oops/util/Duration.h"
#include "oops/util/Printable.h"

#include "util/Calendar.h"
#include "IceConfig.h"
#include "grid/IceMesh.h"
#include "IceModelParameters.h"
#include "state/IceState.h"
#include "state/StateRepair.h"
#include "IceStepper.h"
#include "grid/IceSubgrid.h"
#include "StateMapper.h"
#include "forcing/SubgridForcing.h"
#include "tangent/UpwindTL.h"
#include "transport/Displacement.h"

namespace eckit {
class Configuration;
}
namespace mist {
class ModelAuxControl;
}
namespace ijedi {
class Geometry;
class State;
}

namespace icemodel {

/// The sea-ice model with the interface of ijedi::Model (initialize, step, finalize,
/// timeResolution, variables), so that it can be registered as an i-JEDI model.
///
/// The i-JEDI State holds the category fields. The other prognostic variables of CICE
/// (velocities, stresses, the extra tracers, the radiation restart fields) are not State fields
/// in i-JEDI: the model keeps them in its own IceState, read from the CICE restart at
/// initialize() and written by writeRestart() (see docs/ijedi-wishlist.md).
///
/// With `subgrid.enabled`, the model steps on an ice subgrid (IceSubgrid) built at initialize():
/// the cells with ice, the open ocean that may freeze and a fringe around them, decomposed
/// evenly over the tasks. The State fields are copied to the subgrid before each step and back
/// after it; the cells outside keep their values. The other model fields live on the subgrid
/// and are copied back to the full grid for the restart.
class IceModel : public util::Printable {
 public:
  static const std::string classname() { return "icemodel::IceModel"; }

  IceModel(const ijedi::Geometry &, const eckit::Configuration &);
  ~IceModel();

  /// The first call reads the restart and builds the subgrid and the stepper; a later call
  /// starts a new forecast from the given State and the first call's other variables
  void initialize(ijedi::State &) const;
  void step(ijedi::State &, const mist::ModelAuxControl &) const;
  void finalize(ijedi::State &) const;

  const util::Duration & timeResolution() const { return tstep_; }
  const oops::Variables & variables() const { return vars_; }

  /// Update the CICE restart {datapath, restart_file} (already holding the State, e.g. written
  /// by the cice io) with the model's own variables
  void writeRestart(const eckit::LocalConfiguration & io) const;
  /// Write the full CICE restart {datapath, restart_file} of the State xx: copy the template
  /// there first if copyTemplate (rank 0), then the State fields and the model's own variables
  void writeFullRestart(const ijedi::State & xx, const eckit::LocalConfiguration & io,
                        const std::string & templ, bool copyTemplate) const;
  /// Global budgets of the current state
  Budget budget() const;
  /// The state on the full grid (the model fields outside the State are those of the last
  /// restart write when the model runs on a subgrid)
  const IceState & iceState() const { return *ice_; }
  const IceMesh & mesh() const { return *mesh_; }
  /// The subgrid, or nullptr
  const IceSubgrid * subgrid() const { return subgrid_.get(); }

  /// For drivers that run several copies of the model from one initial state (ice_tlm_test.x),
  /// after initialize(): the state the stepper advances (on the subgrid if any), which the
  /// driver may overwrite; restartWork() restarts the stepper from it exactly as from a restart
  /// file; stepWork() advances it by one model step from t (no i-JEDI State involved).
  IceState & workState() const { return work(); }
  void restartWork(Time t0) const;
  void stepWork(Time t, IceStepper::Part part = IceStepper::Part::all) const;
  /// Velocity mode of the stepper (IceStepper::VelocityMode), e.g. record on the control and
  /// replay on perturbed copies for frozen velocities
  void setVelocityMode(IceStepper::VelocityMode m) const { stepper_->setVelocityMode(m); }
  /// The stepper (after initialize) and the core settings, for the TL drivers
  const IceStepper & stepper() const { return *stepper_; }
  const IceConfig & config() const { return config_; }

  /// Displacement analysis (`displacement` in the YAML): the State fields of the displacement
  static const std::vector<std::string> & displacementVariables();
  bool displacementEnabled() const { return params_.displacement.value().enabled.value(); }
  /// After initialize(): displaces the full-grid state (the State's fields of xx and the model's
  /// other fields) by the displacement of xx (none if xx has no displacement fields), copies it
  /// to the subgrid and restarts the stepper from it; writes the displaced State back to xx with
  /// a zero displacement. With output, also updates the `displacement.output` restart.
  /// Returns the displacement's trajectory, for its tangent linear.
  UpwindTL::Displacement displace(ijedi::State & xx, bool output = true) const;
  /// The transport and the map of the displacement (after initialize)
  const UpwindTL & displacer() const { return *displacer_; }
  const DisplacementMap & displacementMap() const { return *dmap_; }

 private:
  void print(std::ostream &) const override;
  void buildSubgrid(Time t0) const;
  /// With `repair initial state`, makes the State one Icepack can step (StateRepair.h) and
  /// writes it back to xx
  void repair(ijedi::State & xx) const;
  /// The repair of a State's fields (`repair initial state: first guess`, the post-increment
  /// hook of ijedi::State), on a scratch copy of the model's state
  RepairReport repairFieldSet(atlas::FieldSet &) const;
  /// Warnings: ice near the subgrid's edge, freezing outside the subgrid
  void checkSubgrid(const std::string & when) const;
  /// The state the stepper advances (the subgrid's or the full one)
  IceState & work() const { return subgrid_ ? *iceSub_ : *ice_; }

  const ijedi::Geometry & geom_;
  IceModelParameters params_;
  util::Duration tstep_;
  oops::Variables vars_;
  IceConfig config_;
  std::unique_ptr<IceMesh> mesh_;
  std::unique_ptr<StateMapper> mapper_;
  std::unique_ptr<IceState> ice_;
  std::shared_ptr<const ForcingSource> source_;
  ForcingOptions forcingOptions_;
  // built at initialize()
  mutable std::unique_ptr<IceSubgrid> subgrid_;
  mutable std::unique_ptr<IceState> iceSub_;
  mutable std::shared_ptr<const SubgridForcing> subForcing_;
  mutable std::unique_ptr<IceStepper> stepper_;
  mutable bool initialized_ = false;
  /// The full-grid state at the first initialize, before the State was copied in: the variables
  /// outside the State for the later forecasts
  mutable std::unique_ptr<IceState> ice0_;
  /// Displacement analysis: the map from the State's displacement to the U points, the
  /// transport that applies it (on the full grid), and whether the next step is the first
  /// after initialize
  std::unique_ptr<DisplacementMap> dmap_;
  mutable std::unique_ptr<UpwindTL> displacer_;
  mutable bool firstStep_ = false;
  /// Whether this model registered ijedi::State's post-increment hook (cleared at destruction)
  bool hookSet_ = false;
  /// Whether `output restart` has been staged (its template copied) by this process
  mutable bool outputStaged_ = false;
};

}  // namespace icemodel
