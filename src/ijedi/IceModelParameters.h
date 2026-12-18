#pragma once

#include <string>
#include <vector>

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
  oops::Parameter<bool> skipEmpty{"skip empty columns",
                                  "skip the Icepack calls of the columns without ice (the "
                                  "result is the same)", true, this};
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
  oops::Parameter<std::vector<std::string>> hold{
      "hold", "fields taken from the previous record (JRA55 fluxes: fsw, flw, fprecip)", {},
      this};
  oops::Parameter<std::string> convention{
      "convention", "nuopc (potT, rhoa from pbot) or cice standalone (potT = Tair, rhoa = 1.3)",
      "nuopc", this};
  oops::Parameter<bool> capTairOverIce{
      "cap Tair over ice", "Tair <= Tffresh + 0.1 where aice > 0.1 (CICE JRA55)", false, this};
  oops::Parameter<bool> sstAtFreezing{
      "sst at freezing", "sst = freezing temperature of sss (standalone CICE, no mixed layer)",
      false, this};
  oops::Parameter<bool> forcingAtStepEnd{
      "forcing at step end",
      "forcing of a step at its end time, as standalone CICE (default: at its start)", false,
      this};
};

/// The ice subgrid: the model runs on the cells with ice, the open ocean that may freeze and a
/// fringe around them, decomposed evenly over the tasks
class SubgridParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(SubgridParameters, Parameters)
 public:
  oops::Parameter<bool> enabled{"enabled", "run on the ice subgrid", false, this};
  oops::Parameter<int> fringe{"fringe", "ocean cells around the seed cells (> 3)", 8, this};
  oops::Parameter<double> freezingMargin{
      "freezing margin",
      "open ocean with sst - Tf(sss) below this (K) is a seed (not with 'sst at freezing')", 1.0,
      this};
};

/// Repair of the initial State (StateRepair.h), e.g. an analysis whose aicen, vicen, vsnon were
/// changed without regard to their bounds
class RepairParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(RepairParameters, Parameters)
 public:
  oops::Parameter<bool> enabled{"enabled", "repair the State at initialize", false, this};
  oops::Parameter<double> minArea{"min area", "categories with less area are emptied", 1.0e-6,
                                  this};
  oops::Parameter<bool> firstGuess{"first guess", "also repair the State after an increment is "
                                   "added to it (the outer-loop first guess), through "
                                   "ijedi::State's post-increment hook", false, this};
};

/// Displacement analysis: at the start of the first step after initialize, the ice is displaced
/// by the State's displacement (sea_ice_eastward_displacement, sea_ice_northward_displacement,
/// m at the cell centres; zero or absent: no displacement), with the upwind transport of the
/// conserved quantities (Upwind::displace), and the State's displacement is set to zero
class DisplacementParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(DisplacementParameters, Parameters)
 public:
  oops::Parameter<bool> enabled{"enabled", "displace the ice by the State's displacement", false,
                                this};
  /// CICE restart {datapath, restart_file}, which must exist, updated with the displaced initial
  /// state (every model variable), e.g. the analysis of a displacement analysis
  oops::OptionalParameter<eckit::LocalConfiguration> output{"output", this};
};

/// The model: block of the YAML
class IceModelParameters : public oops::Parameters {
  OOPS_CONCRETE_PARAMETERS(IceModelParameters, Parameters)
 public:
  oops::RequiredParameter<util::Duration> tstep{"tstep", "model time step (n Icepack steps)",
                                                this};
  oops::RequiredParameter<IcepackParameters> icepack{"icepack", this};
  oops::Parameter<DynamicsParameters> dynamics{"dynamics", "momentum", DynamicsParameters(), this};
  oops::Parameter<std::string> transport{"transport", "upwind, mpdata or none", "upwind", this};
  oops::Parameter<double> maxCourant{"max courant", "largest outflow fraction per substep",
                                     0.9, this};
  /// forcing: either {constant: {Tair: .., ...}} or the ForcingReaderMOM6 configuration
  oops::RequiredParameter<eckit::LocalConfiguration> forcing{"forcing", this};
  oops::Parameter<AtmosphereParameters> atmosphere{"atmosphere", "missing forcing", AtmosphereParameters(), this};
  /// CICE restart holding the velocities, stresses and extra tracers of the initial state
  /// ({datapath, restart_file}); the initial condition's io by default (driver)
  oops::Parameter<SubgridParameters> subgrid{"subgrid", "ice subgrid", SubgridParameters(),
                                             this};
  oops::OptionalParameter<eckit::LocalConfiguration> restart{"restart", this};
  oops::Parameter<RepairParameters> repair{"repair initial state", "bounds and new ice",
                                           RepairParameters(), this};
  oops::OptionalParameter<std::vector<std::string>> restartVariables{
      "restart variables", "CiceDynRestart variables (all by default)", this};
  oops::Parameter<DisplacementParameters> displacement{"displacement", "displacement analysis",
                                                       DisplacementParameters(), this};
  /// CICE restart {datapath, restart_file[, template][, date]} written at finalize(): the State
  /// fields and the model's own variables at the end of the run (e.g. in a var, the forecast
  /// from the analysis across the window by the final evaluation, the last run to write: the
  /// next cycle's background). The template (default: the restart) is copied at the first write
  /// of the process; with date (ISO), only the runs that end then write.
  oops::OptionalParameter<eckit::LocalConfiguration> outputRestart{"output restart", this};
};

}  // namespace icemodel
