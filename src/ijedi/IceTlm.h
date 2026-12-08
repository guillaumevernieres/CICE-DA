#pragma once

#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "oops/util/DateTime.h"
#include "oops/util/Duration.h"
#include "oops/util/Printable.h"

#include "IceLinearModel.h"
#include "IceModel.h"
#include "StateMapper.h"

namespace ijedi {
class Geometry;
class Increment;
class State;
}  // namespace ijedi
namespace mist {
class ModelAuxControl;
class ModelAuxIncrement;
}  // namespace mist

namespace icemodel {

/// The sea-ice linear model with the interface of ijedi::LinearModel (setTrajectory,
/// initializeTL/stepTL/finalizeTL, initializeAD/stepAD/finalizeAD, timeResolution,
/// stepTrajectory), so that it can be registered as an i-JEDI linear model once i-JEDI has a
/// registration point (docs/ijedi-wishlist.md, #7). It wraps IceLinearModel.
///
/// YAML: model (as for IceModel, with its restart block for the variables outside the State),
/// linear model (LinearModelConfig, and steps: model, the default, or identity: M_k = I, the
/// linear model of 3D-FGAT, which with a displacement analysis keeps the TL of the
/// displacement at step 0 and runs no trajectory), window length (PT6H).
///
/// setTrajectory: the first call starts the model from that state and runs the trajectory of
/// the window (IceLinearModel::setTrajectory: the nonlinear model, the column Jacobians); the
/// later calls (oops calls it at every step of the outer loop's forecast) copy the state to the
/// linear model's trajectory state and do nothing else: the model is deterministic, so its own
/// trajectory is the outer loop's.
/// stepTL / stepAD: the increment's fields are mapped to the model's working grid (the subgrid
/// when there is one; cells outside it keep their increment), stepped by M_k or M_k' with k from
/// the increment's valid time, and mapped back. The model variables outside the State (iage,
/// level ice) start each step at zero.
///
/// Displacement analysis (`model.displacement.enabled`): the nonlinear model displaces the ice
/// by the State's displacement at the start of its first step (IceModel::displace). The first
/// setTrajectory gets the initial State before that, with its displacement: the trajectory is
/// run from the displaced state, and step 0 of the TL starts with the TL of the displacement
/// with respect to the state and to the increment's displacement (consumed: zero after it).
///
/// The increment may hold only some of the State variables (the control variables of a
/// variational analysis). The others are kept in a hidden increment of the model's full State,
/// carried from step to step: zero at initializeTL/AD, dropped at finalizeTL/AD. That is the
/// exact TL of the window for the variables the increment holds, and its adjoint.
class IceTlm : public util::Printable {
 public:
  static const std::string classname() { return "icemodel::IceTlm"; }

  IceTlm(const ijedi::Geometry &, const eckit::Configuration &);
  ~IceTlm();

  void setTrajectory(const ijedi::State &, ijedi::State &, const mist::ModelAuxControl &);

  void initializeTL(ijedi::Increment &) const { hidden_.reset(); }
  void stepTL(ijedi::Increment &, const mist::ModelAuxIncrement &) const;
  void finalizeTL(ijedi::Increment &) const { hidden_.reset(); }

  void initializeAD(ijedi::Increment &) const { hidden_.reset(); }
  void stepAD(ijedi::Increment &, mist::ModelAuxIncrement &) const;
  void finalizeAD(ijedi::Increment &) const { hidden_.reset(); }

  const util::Duration & timeResolution() const { return tstep_; }
  const util::Duration & stepTrajectory() const { return tstep_; }

  /// The wrapped linear model (after the first setTrajectory; not with identity steps)
  const IceLinearModel & linearModel() const { return *lm_; }

 private:
  void print(std::ostream &) const override;
  /// dx (State layout) <- M_k dx or M_k' dx
  void apply(ijedi::Increment &, int k, bool adjoint) const;

  const ijedi::Geometry & geom_;
  eckit::LocalConfiguration conf_;
  util::Duration tstep_;
  util::Duration window_;
  std::unique_ptr<IceModel> model_;
  std::unique_ptr<StateMapper> mapper_;
  std::unique_ptr<IceLinearModel> lm_;
  util::DateTime t0_;
  /// The number of steps of the window (0 before the first setTrajectory)
  int nsteps_ = 0;
  /// The State variables the increment does not hold (nullptr: zero)
  mutable std::unique_ptr<IceState> hidden_;
  /// Displacement analysis: the trajectory of the displacement at the start of step 0 (on the
  /// full grid), whose TL (with respect to the state and to the increment's displacement) comes
  /// before M_0 and whose adjoint after M_0'
  std::unique_ptr<UpwindTL::Displacement> displacement_;
  /// dx (full grid, State layout) <- W_x dx + W_d d(dx), and d(dx) = 0; or the adjoint
  void displacementTL(ijedi::Increment &, IceState & full, bool adjoint) const;
};

}  // namespace icemodel
