#include "IceLinearModel.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "atlas/array.h"
#include "eckit/exception/Exceptions.h"
#include "oops/util/Logger.h"

#include "column/IcepackColumns.h"

namespace icemodel {

namespace {

void copyField(const atlas::Field & src, atlas::Field & dst) {
  const auto s = atlas::array::make_view<const double, 2>(src);
  auto d = atlas::array::make_view<double, 2>(dst);
  for (idx_t n = 0; n < s.shape(0); ++n) {
    for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
  }
}

atlas::FieldSet snapshot(const IceState & st) {
  atlas::FieldSet fs;
  for (const auto & f : st.fields()) {
    atlas::Field c = st.mesh().createField(f.name(), f.shape(1));
    copyField(f, c);
    fs.add(c);
  }
  return fs;
}

void restore(const atlas::FieldSet & fs, IceState & st) {
  for (const auto & f : fs) {
    atlas::Field d = st.field(f.name());
    copyField(f, d);
  }
}

}  // namespace

LinearModelConfig LinearModelConfig::fromConfig(const eckit::Configuration & c) {
  LinearModelConfig lc;
  lc.columnPhysics = c.getString("column physics", lc.columnPhysics);
  if (lc.columnPhysics != "none" && lc.columnPhysics != "icepack") {
    throw eckit::UserError("linear model: column physics is none or icepack", Here());
  }
  return lc;
}

// -------------------------------------------------------------------------------------------------
IceLinearModel::IceLinearModel(const IceModel & model, const LinearModelConfig & config)
    : model_(model), config_(config), mesh_(model.workState().mesh()),
      dims_(model.config().dims) {
  transport_ = std::make_unique<UpwindTL>(mesh_, dims_, model.stepper().columns().tracers(),
                                          model.config().transport,
                                          IcepackColumns::constant("puny"));
  fields_ = transport_->fields();
  if (config_.columnPhysics == "icepack") {
    physics_ = std::make_unique<ColumnPhysicsTL>(mesh_, model.stepper().columns(), dims_);
  }
  dt_ = model.config().dt;
  tstep_ = std::lround(model.timeResolution().toSeconds());
}

void IceLinearModel::setTrajectory(Time t0, int nsteps) {
  IceState & work = model_.workState();
  steps_.clear();
  wall_.clear();
  t0_ = t0;
  atlas::FieldSet traj = snapshot(work);
  model_.setVelocityMode(IceStepper::VelocityMode::record);
  if (physics_) physics_->reset(nsteps);
  for (int k = 0; k < nsteps; ++k) {
    const Time t = t0 + k * tstep_;
    const auto c0 = std::chrono::steady_clock::now();
    Step st;
    st.t = t;
    st.x = traj;
    // the trajectory step, recording its dynamics
    restore(traj, work);
    model_.restartWork(t);
    model_.stepWork(t);
    atlas::FieldSet next = snapshot(work);
    long recs = 0, bytes = 0;
    if (physics_) {
      // the split step with the velocities just recorded: transport, then the column physics
      // from the transported state, recording L_k's tape
      model_.setVelocityMode(IceStepper::VelocityMode::replay);
      restore(st.x, work);
      model_.restartWork(t);
      model_.stepWork(t, IceStepper::Part::dynamics);
      physics_->start(k);
      model_.stepWork(t, IceStepper::Part::physics);
      physics_->stop();
      model_.setVelocityMode(IceStepper::VelocityMode::record);
      recs = physics_->records(k, &bytes);
    }
    traj = std::move(next);
    const double w = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    wall_.push_back(w);
    oops::Log::info() << "IceLinearModel: step " << k + 1 << " of " << nsteps << ": trajectory "
                      << w << " s; column physics " << config_.columnPhysics;
    if (physics_) oops::Log::info() << " (" << recs << " records, " << bytes / 1048576.0 << " MB on task 0)";
    oops::Log::info() << std::endl;
    steps_.push_back(std::move(st));
  }
  restore(traj, work);
  model_.setVelocityMode(IceStepper::VelocityMode::replay);
}

// -------------------------------------------------------------------------------------------------
std::vector<UpwindTL::Trajectory> IceLinearModel::transportTrajectory(int k) const {
  const Step & st = steps_[k];
  IceState x(mesh_, dims_);
  restore(st.x, x);
  const long nsub = std::lround(tstep_ / dt_);
  std::vector<UpwindTL::Trajectory> out;
  for (long s = 0; s < nsub; ++s) {
    const Time t = st.t + static_cast<Time>(std::lround(s * dt_));
    if (!model_.stepper().recordedVelocities(t, x)) {
      throw std::runtime_error("IceLinearModel: no recorded velocities at " + toIso(t));
    }
    out.push_back(transport_->linearize(x, dt_));
    x.haloExchange();
  }
  return out;
}

void IceLinearModel::columnTL(const Step & st, IceState & dx, bool adjoint) const {
  // column physics: none (L = I)
  if (!physics_) return;
  const int k = static_cast<int>(&st - steps_.data());
  physics_->apply(k, dx, adjoint);
}

void IceLinearModel::transportTL(int k, IceState & dx) const {
  IceState tmp(mesh_, dims_);
  for (const auto & tr : transportTrajectory(k)) {
    transport_->tl(tr, dx, tmp);
    for (const auto & f : fields_) {
      atlas::Field d = dx.field(f);
      copyField(tmp.field(f), d);
    }
  }
}

void IceLinearModel::stepTL(int k, IceState & dx) const {
  transportTL(k, dx);
  columnTL(steps_[k], dx, false);
}

void IceLinearModel::stepAD(int k, IceState & dx) const {
  columnTL(steps_[k], dx, true);
  const std::vector<UpwindTL::Trajectory> trs = transportTrajectory(k);
  IceState tmp(mesh_, dims_);
  for (size_t s = trs.size(); s-- > 0;) {
    transport_->ad(trs[s], dx, tmp);
    for (const auto & f : fields_) {
      atlas::Field d = dx.field(f);
      copyField(tmp.field(f), d);
    }
  }
}

void IceLinearModel::forecastTL(IceState & dx) const {
  for (int k = 0; k < nsteps(); ++k) stepTL(k, dx);
}

void IceLinearModel::forecastAD(IceState & dx) const {
  for (int k = nsteps(); k-- > 0;) stepAD(k, dx);
}

}  // namespace icemodel
