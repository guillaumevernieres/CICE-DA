#include "IceStepper.h"

#include <cmath>
#include <stdexcept>

#include "atlas/array.h"

#include "Upwind.h"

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
  forcing_ = std::make_unique<Forcing>(mesh_, std::move(source), forcingOptions);
  forcingFields_ = forcing_->createFields();
  dynamics_ = std::make_unique<Dynamics>(mesh_, config_.dynamics, constants_);
  dynFields_ = Dynamics::createFields(mesh_);
  if (config_.transport.scheme == "upwind") {
    transport_ = std::make_unique<Upwind>(mesh_, config_.dims, columns_->tracers(),
                                          config_.transport, IcepackColumns::constant("puny"));
  } else if (config_.transport.scheme != "none") {
    throw std::runtime_error("IceStepper: unknown transport " + config_.transport.scheme);
  }
}

// -------------------------------------------------------------------------------------------------
void IceStepper::initialize(IceState & state, Time t0) {
  state.haloExchange();
  columns_->stateToColumns(state);
  forcing_->evaluate(t0, forcingFields_);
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
void IceStepper::step(IceState & state, Time t0, double length) {
  const long n = std::lround(length / config_.dt);
  if (n < 1 || std::abs(n * config_.dt - length) > 1.0e-6) {
    throw std::runtime_error("IceStepper: the model step must be a multiple of dt");
  }
  for (long s = 0; s < n; ++s) substep(state, t0 + static_cast<Time>(std::lround(s * config_.dt)));
}

void IceStepper::substep(IceState & state, Time t) {
  const double dt = config_.dt;
  const Time tEnd = t + static_cast<Time>(std::lround(dt));

  // forcing at the start of the substep
  forcing_->evaluate(t, forcingFields_);
  columns_->forcingToColumns(forcingFields_);
  columns_->resetFluxes();
  columns_->nodeToColumns(state.field("strocnxT"), "strocnxT");
  columns_->nodeToColumns(state.field("strocnyT"), "strocnyT");

  // vertical thermodynamics, thickness distribution
  if (config_.thermodynamics) {
    columns_->stepThermo(dt, tEnd);
    columns_->columnsToState(state);
    state.haloExchange();
  }

  // dynamics
  if (config_.dynamics.rheology != DynamicsConfig::Rheology::none) {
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

  // transport
  lastNsub_ = 0;
  if (transport_) lastNsub_ = transport_->step(state, dt);

  // ridging with the model's strain rates
  columns_->stateToColumns(state);
  if (config_.ridging) {
    columns_->nodeToColumns(dynFields_.field("rdg_conv"), "rdg_conv");
    columns_->nodeToColumns(dynFields_.field("rdg_shear"), "rdg_shear");
    columns_->stepRidge(dt);
  }

  // albedos and shortwave for the next step
  if (config_.thermodynamics) columns_->stepRadiation(dt, tEnd);

  columns_->columnsToState(state);
  columns_->restartExtrasToState(state);
  state.haloExchange();
}

Budget IceStepper::budget(const IceState & state) const {
  return computeBudget(state, constants_.rhoi, constants_.rhos);
}

}  // namespace icemodel
