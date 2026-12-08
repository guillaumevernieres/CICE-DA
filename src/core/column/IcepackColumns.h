#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "atlas/field.h"

#include "util/Calendar.h"
#include "IceConfig.h"
#include "grid/IceMesh.h"
#include "state/IceState.h"

namespace icemodel {

/// Icepack aborted in a column. Thrown on every task at once (the check is collective), so that
/// a caller may recover, e.g. drop a perturbed run and go on with the next.
class IcepackAbort : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Where an Icepack tracer lives in the IceState: field, layer within the category, and its
/// conservation rule (trcr_depend, trcr_base, strata), for transport.
struct TracerInfo {
  int index = 0;           // Icepack tracer index (1-based)
  std::string field;       // IceState field
  int layer = 0;           // layer within the category (0 for single-level tracers)
  int nlayers = 1;
  int base = 0;            // 0: ice area, 1: ice volume, 2: snow volume
  std::vector<int> strata; // Icepack indices of the tracers this one is carried on
};

/// The Icepack columns of this task: one per owned node (land nodes are skipped inside the
/// bridge). Icepack keeps module state (the column arrays, including the absorbed shortwave that
/// one step leaves for the next), so only one instance at a time owns it: the one constructed or
/// activated last. Several models in one process (a 4D-Var's nonlinear model and the linear
/// model's trajectory) each check active() before a step and, if another took the columns over,
/// activate() and restart from their state (IceStepper::step), which continues exactly.
class IcepackColumns {
 public:
  IcepackColumns(const IceMesh &, const IceConfig &);
  ~IcepackColumns();
  /// Whether this instance owns Icepack's column arrays; activate() reallocates them for it (their
  /// contents are then to be restarted from the state)
  bool active() const { return active_ == this; }
  void activate();

  const std::vector<TracerInfo> & tracers() const { return tracers_; }
  int ntrcr() const { return ntrcr_; }
  /// Icepack constants (rhoi, rhos, rhow, dragio, gravit, omega, puny, ...)
  static double constant(const std::string & name);
  static int setting(const std::string & name);
  /// Icepack's parameters from the namelist (once per process; the constructor calls it):
  /// enough for constant(), setting() and freezingTemperature() before any columns exist
  static void initParameters(const IceConfig &);
  static double freezingTemperature(double sss);
  /// Icepack's mushy-layer temperature of a layer enthalpy and salinity, and its inverse
  /// (ktherm = 2)
  static double mushyTemperature(double q, double s);
  static double mushyEnthalpy(double t, double s);
  /// Category thickness bounds hin_max (ncat + 1 values), after initParameters
  static std::vector<double> categoryBounds();
  /// Write Icepack's parameters, tracer flags, sizes and indices to a file
  static void writeParameters(const std::string & path);

  /// State -> columns (aicen, vicen, vsnon, tracers) and aggregation
  void stateToColumns(const IceState &);
  /// Columns -> state (owned nodes; the caller exchanges halos)
  void columnsToState(IceState &) const;
  /// Restart fields of the radiation and coupling (scale_factor, swv*, coszen, strocn*T,
  /// fsnow) and the level-pond arrays dhs, ffrac: state -> columns (initialisation only)
  void restartExtrasToColumns(const IceState &);
  void restartExtrasToState(IceState &) const;

  /// Forcing (node FieldSet with the Forcing names) -> columns
  void forcingToColumns(const atlas::FieldSet &);
  /// Node field (1 level) <-> column array of that name (e.g. "strocnxT", "rdg_conv")
  void nodeToColumns(const atlas::Field &, const std::string & array);
  void columnsToNode(const std::string & array, atlas::Field &) const;

  void resetFluxes();
  /// Radiation of the initial state (restart: keep the restart's scale_factor)
  void initShortwave(double dt, Time tEnd, bool restart);
  /// prep_radiation, therm1, therm2, aggregate; tEnd = end of the time step
  void stepThermo(double dt, Time tEnd);
  void strength();
  void stepRidge(double dt);
  void stepRadiation(double dt, Time tEnd);

  /// Column c is node ownedNodes()[c]
  idx_t nColumns() const { return ncol_; }
  double * array(const std::string & name, int & rank, int shape[3]) const;

 private:
  void check(int ierr, const std::string & where) const;

  const IceMesh & mesh_;
  IceDims dims_;
  int ncol_ = 0;
  int ntrcr_ = 0;
  std::vector<TracerInfo> tracers_;
  static bool initialised_;
  static const IcepackColumns * active_;
  std::vector<double> lat_, lon_, wet_;
  bool skipEmpty_ = false;
};

}  // namespace icemodel
