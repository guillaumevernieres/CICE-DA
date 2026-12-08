#pragma once

#include <string>

#include "state/IceState.h"
#include "util/Namelist.h"

namespace icemodel {

/// Momentum and rheology settings (CICE ice_in dynamics_nml values where CICE has them).
struct DynamicsConfig {
  enum class Rheology { none, freeDrift, mevp };
  Rheology rheology = Rheology::freeDrift;
  int mevpIterations = 120;      // fixed number of mEVP iterations per dynamics step
  double alpha = 300.0;          // mEVP stress relaxation (Kimmritz et al. 2015)
  double beta = 300.0;           // mEVP momentum relaxation
  int freeDriftIterations = 8;   // Picard iterations of the implicit water drag in free drift
  double deltaMin = 1.0e-11;     // minimum Delta (1/s), CICE deltaminEVP
  double eYieldCurve = 2.0;      // e_yieldcurve
  double ePlasticPot = 2.0;      // e_plasticpot
  double Ktens = 0.0;            // tensile strength factor
  double dynAreaMin = 1.0e-3;    // dyn_area_min
  double dynMassMin = 1.0e-2;    // dyn_mass_min (kg/m^2)
  double turningAngle = 0.0;     // ocean turning angle (degrees): CICE cosw = 1, sinw = 0
  /// Sea-surface tilt: "geostrophic" (-m f k x u_ocn, CICE ssh_stress = 'geostrophic'),
  /// "forcing" (ss_tltx, ss_tlty from the forcing) or "none"
  std::string tilt = "geostrophic";
};

struct TransportConfig {
  std::string scheme = "upwind";  // "upwind", "mpdata" or "none"
  double maxCourant = 0.9;        // largest outflow fraction of a cell per transport substep
};

/// Settings of the core model (no oops): filled from the YAML by the i-JEDI adapter, or by tests.
struct IceConfig {
  IceDims dims;
  double dt = 300.0;              // Icepack (and dynamics) time step (s)
  Namelist namelist;              // CICE ice_in (column physics, dynamics parameters)
  std::string gridIce = "B";
  bool thermodynamics = true;
  bool ridging = true;
  /// Skip the Icepack calls of the columns without ice (icemodel_icepack_bridge column_empty):
  /// the same result with less work
  bool skipEmptyColumns = true;
  DynamicsConfig dynamics;
  TransportConfig transport;
  // Atmosphere quantities that the CICE history does not provide (see Forcing)
  double pbot = 101325.0;         // pressure of the lowest atmospheric level (Pa)
  double zlvl = 10.0;             // height of the lowest atmospheric level (m)
};

}  // namespace icemodel
