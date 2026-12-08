#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atlas/field.h"
#include "eckit/config/Configuration.h"

#include "util/Calendar.h"
#include "IceModel.h"
#include "tangent/ColumnPhysicsTL.h"
#include "tangent/UpwindTL.h"

namespace icemodel {

/// Settings of the linear model (YAML keys in brackets)
struct LinearModelConfig {
  /// The column physics TL of every step (column physics): none (the transport TL only; the
  /// column physics passes increments through unchanged) or icepack (the TL/AD of Icepack's
  /// column physics on the trajectory's branches, ColumnPhysicsTL)
  std::string columnPhysics = "none";
  static LinearModelConfig fromConfig(const eckit::Configuration &);
};

/// The tangent linear and adjoint of the ice model over a window, split per model step k as
///     M_k = L_k A_k,
/// A_k the transport TL with the trajectory's velocities (UpwindTL, every substep of the step)
/// and L_k the column physics TL of the step (column physics: none, L_k = I; icepack, Icepack's
/// TL about the split trajectory: the column physics of the step from the transported state,
/// with the recorded ridging forcing, as IceStepper::Part::physics runs it). The adjoint is
/// M_k' = A_k' L_k', in reverse.
///
/// Increments are IceStates on the model's working mesh (the subgrid when there is one), read
/// and written on the owned nodes. A acts on every transported field (aicen, vicen, vsnon and
/// the tracers).
///
/// setTrajectory runs the nonlinear model from its working state (IceModel::initialize done),
/// recording its velocities, and keeps per step the trajectory state at the start of the step
/// (the transport TL recomputes its upwind trajectory from it, about 0.1 s per hour at 1/4
/// degree, instead of storing 12 states per hour). The model's working state is left at the
/// end of the window, and its stepper keeps the recorded velocities. With column physics:
/// icepack, every step is also run split (transport, then the column physics recording the
/// tape of L_k), which doubles the cost of the trajectory.
class IceLinearModel {
 public:
  IceLinearModel(const IceModel &, const LinearModelConfig &);

  /// The trajectory over nsteps model steps from t0
  void setTrajectory(Time t0, int nsteps);
  const LinearModelConfig & config() const { return config_; }
  int nsteps() const { return static_cast<int>(steps_.size()); }
  Time startTime() const { return t0_; }

  /// dx <- M_k dx and dx <- M_k' dx for one step, and over the whole window
  void stepTL(int k, IceState & dx) const;
  void stepAD(int k, IceState & dx) const;
  void forecastTL(IceState & dx) const;
  void forecastAD(IceState & dx) const;
  /// The two halves of step k's TL: dx <- A_k dx, and dx <- L_k dx (stepTL is both, in order)
  void transportTL(int k, IceState & dx) const;
  void columnTL(int k, IceState & dx) const { columnTL(steps_[k], dx, false); }

  /// The fields an increment carries (the transported fields)
  const std::vector<std::string> & fields() const { return fields_; }
  const IceMesh & mesh() const { return mesh_; }
  /// Wall time of setTrajectory per step
  const std::vector<double> & wallTimes() const { return wall_; }

 private:
  struct Step {
    Time t;
    atlas::FieldSet x;   // trajectory state at the start of the step (all fields, with halo)
  };
  /// The upwind trajectories of the substeps of step k
  std::vector<UpwindTL::Trajectory> transportTrajectory(int k) const;
  void columnTL(const Step &, IceState & dx, bool adjoint) const;

  const IceModel & model_;
  LinearModelConfig config_;
  const IceMesh & mesh_;
  IceDims dims_;
  std::unique_ptr<UpwindTL> transport_;
  std::unique_ptr<ColumnPhysicsTL> physics_;
  std::vector<std::string> fields_;
  double dt_ = 0.0;
  long tstep_ = 0;
  Time t0_ = 0;
  std::vector<Step> steps_;
  std::vector<double> wall_;
};

}  // namespace icemodel
