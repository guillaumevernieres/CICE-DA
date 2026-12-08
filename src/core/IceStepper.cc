#include "IceStepper.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "atlas/array.h"

#include "transport/Mpdata.h"
#include "util/Timers.h"
#include "transport/Upwind.h"

namespace icemodel {

IceStepper::IceStepper(const IceMesh & mesh, const IceConfig & config,
                       std::shared_ptr<const ForcingSource> source,
                       const ForcingOptions & forcingOptions)
    : mesh_(mesh), config_(config) {
  if (config_.gridIce != "B") {
    throw std::runtime_error("IceStepper: grid_ice = " + config_.gridIce
                             + " is not implemented (only the B grid of the GFS run)");
  }
  columns_ = std::make_unique<IcepackColumns>(mesh_, config_);
  constants_.rhoi = IcepackColumns::constant("rhoi");
  constants_.rhos = IcepackColumns::constant("rhos");
  constants_.rhow = IcepackColumns::constant("rhow");
  constants_.dragio = IcepackColumns::constant("dragio");
  constants_.gravit = IcepackColumns::constant("gravit");
  ForcingOptions fo = forcingOptions;
  fo.Tffresh = IcepackColumns::constant("Tffresh");
  forcing_ = std::make_unique<Forcing>(mesh_, std::move(source), fo);
  forcingFields_ = forcing_->createFields();
  aice_ = mesh_.createField("aice", 1);
  dynamics_ = std::make_unique<Dynamics>(mesh_, config_.dynamics, constants_);
  dynFields_ = Dynamics::createFields(mesh_);
  if (config_.transport.scheme == "upwind") {
    transport_ = std::make_unique<Upwind>(mesh_, config_.dims, columns_->tracers(),
                                          config_.transport, IcepackColumns::constant("puny"));
  } else if (config_.transport.scheme == "mpdata") {
    transport_ = std::make_unique<Mpdata>(mesh_, config_.dims, columns_->tracers(),
                                          config_.transport, IcepackColumns::constant("puny"));
  } else if (config_.transport.scheme != "none") {
    throw std::runtime_error("IceStepper: unknown transport " + config_.transport.scheme);
  }
}

// -------------------------------------------------------------------------------------------------
void IceStepper::initialize(IceState & state, Time t0) {
  if (!columns_->active()) columns_->activate();
  state.haloExchange();
  columns_->stateToColumns(state);
  evaluateForcing(state, t0);
  columns_->forcingToColumns(forcingFields_);
  // the radiation restart fields of CICE, when the restart has them
  const auto sf = atlas::array::make_view<const double, 2>(state.field("scale_factor"));
  double maxsf = 0.0;
  for (const idx_t n : mesh_.ownedNodes()) maxsf = std::max(maxsf, std::abs(sf(n, 0)));
  mesh_.comm().allReduceInPlace(maxsf, eckit::mpi::max());
  const bool radiationRestart = maxsf > 0.0;
  if (radiationRestart) columns_->restartExtrasToColumns(state);
  columns_->initShortwave(config_.dt, t0, radiationRestart);
  // the state keeps the restart's values until the first step (a zero-length run writes the
  // restart back unchanged)
}

// -------------------------------------------------------------------------------------------------
void IceStepper::step(IceState & state, Time t0, double length, Part part) {
  // another stepper of the process used Icepack's columns since our last step: restart from the
  // state (its restart fields are updated every step, so this continues exactly)
  if (!columns_->active()) initialize(state, t0);
  const long n = std::lround(length / config_.dt);
  if (n < 1 || std::abs(n * config_.dt - length) > 1.0e-6) {
    throw std::runtime_error("IceStepper: the model step must be a multiple of dt");
  }
  if (part != Part::all && velocityMode_ != VelocityMode::replay) {
    throw std::runtime_error("IceStepper: the physics or dynamics part alone needs frozen"
                             " velocities (replay)");
  }
  if (part == Part::physics) {
    // the columns from the state: a dynamics part may have moved the ice since the last
    // physics
    ScopedTimer st(timers(), "columns <-> state");
    columns_->stateToColumns(state);
  }
  for (long s = 0; s < n; ++s) {
    substep(state, t0 + static_cast<Time>(std::lround(s * config_.dt)), part);
  }
  // The substeps read and write the owned nodes only (dynamics and transport exchange what they
  // need): the halo is brought up to date once, at the end of the model step.
  ScopedTimer st(timers(), "state halo exchange");
  state.haloExchange();
}

void IceStepper::closePack(IceState & state) {
  if (!config_.ridging) return;
  ScopedTimer st(timers(), "ridging");
  columns_->stateToColumns(state);
  atlas::Field zero = mesh_.createField("zero", 1);
  atlas::array::make_view<double, 2>(zero).assign(0.0);
  columns_->nodeToColumns(zero, "rdg_conv");
  columns_->nodeToColumns(zero, "rdg_shear");
  columns_->stepRidge(config_.dt);
  columns_->columnsToState(state);
  state.haloExchange();
}

void IceStepper::substep(IceState & state, Time t, Part part) {
  const double dt = config_.dt;
  const Time tEnd = t + static_cast<Time>(std::lround(dt));

  if (part == Part::dynamics) {
    // the recorded velocities (not the ocean stress, which the physics part takes in the
    // full model's sequence), and the transport
    {
      ScopedTimer st(timers(), "dynamics (replay)");
      replayDynamics(state, t, true);
    }
    lastNsub_ = 0;
    if (transport_) {
      ScopedTimer st(timers(), "transport");
      lastNsub_ = transport_->step(state, dt);
    }
    return;
  }

  // forcing at the start of the substep (or at its end: ForcingOptions::atStepEnd)
  {
    ScopedTimer st(timers(), "forcing");
    evaluateForcing(state, forcing_->options().atStepEnd ? tEnd : t);
    columns_->forcingToColumns(forcingFields_);
    columns_->resetFluxes();
    columns_->nodeToColumns(state.field("strocnxT"), "strocnxT");
    columns_->nodeToColumns(state.field("strocnyT"), "strocnyT");
  }

  if (part == Part::physics) {
    // the recorded ocean stress and strain rates of this substep. Ridging comes first: in the
    // split the transport of the whole model step has already run, and ridging closes the
    // area that convergence piled up above 1 before the thermodynamics checks it.
    {
      ScopedTimer st(timers(), "dynamics (replay)");
      replayDynamics(state, t);
    }
    if (config_.ridging) {
      ScopedTimer st(timers(), "ridging");
      columns_->nodeToColumns(dynFields_.field("rdg_conv"), "rdg_conv");
      columns_->nodeToColumns(dynFields_.field("rdg_shear"), "rdg_shear");
      columns_->stepRidge(dt);
    }
    if (config_.thermodynamics) {
      {
        ScopedTimer st(timers(), "thermodynamics");
        columns_->stepThermo(dt, tEnd);
      }
      ScopedTimer st(timers(), "radiation");
      columns_->stepRadiation(dt, tEnd);
    }
    ScopedTimer st(timers(), "columns <-> state");
    columns_->columnsToState(state);
    columns_->restartExtrasToState(state);
    return;
  }

  // vertical thermodynamics, thickness distribution
  if (config_.thermodynamics) {
    {
      ScopedTimer st(timers(), "thermodynamics");
      columns_->stepThermo(dt, tEnd);
    }
    ScopedTimer st(timers(), "columns <-> state");
    columns_->columnsToState(state);
  }

  // dynamics
  if (velocityMode_ == VelocityMode::replay) {
    ScopedTimer st(timers(), "dynamics (replay)");
    replayDynamics(state, t);
    for (const char * name : {"strocnxT", "strocnyT"}) {
      columns_->nodeToColumns(state.field(name), name);
    }
  } else if (config_.dynamics.rheology != DynamicsConfig::Rheology::none) {
    ScopedTimer st(timers(), "dynamics");
    columns_->strength();
    for (const char * name : {"aice", "vice", "vsno", "strength", "strairxT", "strairyT"}) {
      columns_->columnsToNode(name, dynFields_.field(name));
    }
    for (const char * name : {"uocn", "vocn", "ss_tltx", "ss_tlty"}) {
      auto dst = atlas::array::make_view<double, 2>(dynFields_.field(name));
      const auto src = atlas::array::make_view<const double, 2>(forcingFields_.field(name));
      for (idx_t n = 0; n < mesh_.nNodes(); ++n) dst(n, 0) = src(n, 0);
    }
    dynamics_->step(state, dynFields_, dt);
    for (const char * name : {"strocnxT", "strocnyT"}) {
      auto dst = atlas::array::make_view<double, 2>(state.field(name));
      const auto src = atlas::array::make_view<const double, 2>(dynFields_.field(name));
      for (const idx_t n : mesh_.ownedNodes()) dst(n, 0) = src(n, 0);
      columns_->nodeToColumns(state.field(name), name);
    }
  } else {
    for (const char * name : {"rdg_conv", "rdg_shear", "divu", "shear"}) {
      atlas::array::make_view<double, 2>(dynFields_.field(name)).assign(0.0);
    }
  }
  if (velocityMode_ == VelocityMode::record) recordDynamics(state, t);

  // transport
  lastNsub_ = 0;
  if (transport_) {
    ScopedTimer st(timers(), "transport");
    lastNsub_ = transport_->step(state, dt);
  }

  // ridging with the model's strain rates
  {
    ScopedTimer st(timers(), "columns <-> state");
    columns_->stateToColumns(state);
  }
  if (config_.ridging) {
    ScopedTimer st(timers(), "ridging");
    columns_->nodeToColumns(dynFields_.field("rdg_conv"), "rdg_conv");
    columns_->nodeToColumns(dynFields_.field("rdg_shear"), "rdg_shear");
    columns_->stepRidge(dt);
  }

  // albedos and shortwave for the next step
  if (config_.thermodynamics) {
    ScopedTimer st(timers(), "radiation");
    columns_->stepRadiation(dt, tEnd);
  }

  ScopedTimer st(timers(), "columns <-> state");
  columns_->columnsToState(state);
  columns_->restartExtrasToState(state);
}

namespace {
const char * const kRecordedState[] = {"uvel", "vvel", "iceumask", "strocnxT", "strocnyT"};
const char * const kRecordedDyn[] = {"rdg_conv", "rdg_shear", "divu", "shear"};
}  // namespace

void IceStepper::recordDynamics(const IceState & state, Time t) {
  std::vector<std::vector<double>> rec;
  auto keep = [&rec](const atlas::Field & f) {
    const auto v = atlas::array::make_view<const double, 2>(f);
    std::vector<double> x(v.shape(0));
    for (idx_t n = 0; n < v.shape(0); ++n) x[n] = v(n, 0);
    rec.push_back(std::move(x));
  };
  for (const char * name : kRecordedState) keep(state.field(name));
  for (const char * name : kRecordedDyn) keep(dynFields_.field(name));
  record_[t] = std::move(rec);
}

bool IceStepper::recordedVelocities(Time t, IceState & state) const {
  const auto it = record_.find(t);
  if (it == record_.end()) return false;
  for (size_t k = 0; k < 3; ++k) {   // uvel, vvel, iceumask
    auto v = atlas::array::make_view<double, 2>(state.field(kRecordedState[k]));
    const std::vector<double> & x = it->second[k];
    for (idx_t n = 0; n < v.shape(0); ++n) v(n, 0) = x[n];
  }
  return true;
}

void IceStepper::replayDynamics(IceState & state, Time t, bool velocitiesOnly) {
  const auto it = record_.find(t);
  if (it == record_.end()) {
    throw std::runtime_error("IceStepper: no recorded dynamics at " + toIso(t)
                             + " to replay (frozen velocities)");
  }
  size_t k = 0;
  auto put = [&](atlas::Field & f) {
    auto v = atlas::array::make_view<double, 2>(f);
    const std::vector<double> & x = it->second[k++];
    for (idx_t n = 0; n < v.shape(0); ++n) v(n, 0) = x[n];
  };
  for (const char * name : kRecordedState) {
    if (velocitiesOnly && (std::string(name) == "strocnxT" || std::string(name) == "strocnyT")) {
      ++k;
      continue;
    }
    put(state.field(name));
  }
  if (velocitiesOnly) return;
  for (const char * name : kRecordedDyn) put(dynFields_.field(name));
}

void IceStepper::evaluateForcing(const IceState & state, Time t) {
  const ForcingOptions & fo = forcing_->options();
  if (fo.capTairOverIce) {
    const auto an = atlas::array::make_view<const double, 2>(state.field("aicen"));
    auto a = atlas::array::make_view<double, 2>(aice_);
    for (idx_t n = 0; n < mesh_.nNodes(); ++n) {
      double s = 0.0;
      for (idx_t k = 0; k < an.shape(1); ++k) s += an(n, k);
      a(n, 0) = s;
    }
  }
  forcing_->evaluate(t, forcingFields_, &aice_);
  if (fo.sstAtFreezing) {
    const auto sss = atlas::array::make_view<const double, 2>(forcingFields_.field("sss"));
    auto sst = atlas::array::make_view<double, 2>(forcingFields_.field("sst"));
    for (idx_t n = 0; n < mesh_.nNodes(); ++n) {
      sst(n, 0) = IcepackColumns::freezingTemperature(sss(n, 0));
    }
  }
}

// -------------------------------------------------------------------------------------------------
Budget IceStepper::budget(const IceState & state) const {
  return computeBudget(state, constants_.rhoi, constants_.rhos);
}

}  // namespace icemodel
