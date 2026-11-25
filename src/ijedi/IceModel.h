#pragma once

#include <memory>
#include <ostream>
#include <string>

#include "eckit/config/LocalConfiguration.h"
#include "oops/base/Variables.h"
#include "oops/util/Duration.h"
#include "oops/util/Printable.h"

#include "Calendar.h"
#include "IceConfig.h"
#include "IceMesh.h"
#include "IceModelParameters.h"
#include "IceState.h"
#include "IceStepper.h"
#include "StateMapper.h"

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
class IceModel : public util::Printable {
 public:
  static const std::string classname() { return "icemodel::IceModel"; }

  IceModel(const ijedi::Geometry &, const eckit::Configuration &);
  ~IceModel();

  void initialize(ijedi::State &) const;
  void step(ijedi::State &, const mist::ModelAuxControl &) const;
  void finalize(ijedi::State &) const;

  const util::Duration & timeResolution() const { return tstep_; }
  const oops::Variables & variables() const { return vars_; }

  /// Update the CICE restart {datapath, restart_file} (already holding the State, e.g. written
  /// by the cice io) with the model's own variables
  void writeRestart(const eckit::LocalConfiguration & io) const;
  /// Global budgets of the current state
  Budget budget() const;
  const IceState & iceState() const { return *ice_; }
  const IceMesh & mesh() const { return *mesh_; }

 private:
  void print(std::ostream &) const override;

  const ijedi::Geometry & geom_;
  IceModelParameters params_;
  util::Duration tstep_;
  oops::Variables vars_;
  IceConfig config_;
  std::unique_ptr<IceMesh> mesh_;
  std::unique_ptr<StateMapper> mapper_;
  std::unique_ptr<IceState> ice_;
  std::unique_ptr<IceStepper> stepper_;
  mutable bool initialized_ = false;
};

}  // namespace icemodel
