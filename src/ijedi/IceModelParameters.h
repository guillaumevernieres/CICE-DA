#pragma once

#include <string>

#include "eckit/config/LocalConfiguration.h"
#include "oops/util/Duration.h"
#include "oops/util/parameters/OptionalParameter.h"
#include "oops/util/parameters/Parameter.h"
#include "oops/util/parameters/Parameters.h"
#include "oops/util/parameters/RequiredParameter.h"

namespace icemodel {

class IcepackParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(IcepackParameters, Parameters)
 public:
  oops::Parameter<double> dt{"dt", "Icepack (and dynamics) time step (s)", 300.0, this};
  oops::RequiredParameter<std::string> namelist{"namelist", "CICE ice_in namelist", this};
  oops::Parameter<bool> thermodynamics{"thermodynamics", "run the column thermodynamics",
                                       true, this};
  oops::Parameter<bool> ridging{"ridging", "ridging from the model strain rates", true, this};
};

class MevpParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(MevpParameters, Parameters)
 public:
  oops::Parameter<int> iterations{"iterations", "fixed number of mEVP iterations", 120, this};
  oops::Parameter<double> alpha{"alpha", "stress relaxation", 300.0, this};
  oops::Parameter<double> beta{"beta", "momentum relaxation", 300.0, this};
};

class DynamicsParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(DynamicsParameters, Parameters)
 public:
  oops::Parameter<std::string> rheology{"rheology", "free drift, mevp or none", "free drift",
                                        this};
  oops::Parameter<MevpParameters> mevp{"mevp", "mEVP settings", MevpParameters(), this};
  oops::Parameter<int> freeDriftIterations{"free drift iterations",
                                           "Picard iterations of the water drag", 8, this};
  oops::Parameter<std::string> tilt{"tilt", "geostrophic, forcing or none", "geostrophic",
                                    this};
};

class AtmosphereParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(AtmosphereParameters, Parameters)
 public:
  oops::Parameter<double> pbot{"pbot", "lowest-level pressure (Pa) for potT and rhoa",
                               101325.0, this};
  oops::Parameter<double> zlvl{"zlvl", "lowest-level height (m)", 10.0, this};
  oops::Parameter<bool> interpolate{"interpolate", "linear in time between records", true,
                                    this};
};

/// The model: block of the YAML
class IceModelParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(IceModelParameters, Parameters)
 public:
  oops::RequiredParameter<util::Duration> tstep{"tstep", "model time step (n Icepack steps)",
                                                this};
  oops::RequiredParameter<IcepackParameters> icepack{"icepack", this};
  oops::Parameter<DynamicsParameters> dynamics{"dynamics", "momentum", DynamicsParameters(), this};
  oops::Parameter<std::string> transport{"transport", "upwind or none", "upwind", this};
  oops::Parameter<double> maxCourant{"max courant", "largest outflow fraction per substep",
                                     0.9, this};
  /// forcing: either {constant: {Tair: .., ...}} or the ForcingReaderMOM6 configuration
  oops::RequiredParameter<eckit::LocalConfiguration> forcing{"forcing", this};
  oops::Parameter<AtmosphereParameters> atmosphere{"atmosphere", "missing forcing", AtmosphereParameters(), this};
  /// CICE restart holding the velocities, stresses and extra tracers of the initial state
  /// ({datapath, restart_file}); the initial condition's io by default (driver)
  oops::OptionalParameter<eckit::LocalConfiguration> restart{"restart", this};
  oops::OptionalParameter<std::vector<std::string>> restartVariables{
      "restart variables", "CiceDynRestart variables (all by default)", this};
};

}  // namespace icemodel
