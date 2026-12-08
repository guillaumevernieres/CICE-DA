#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "atlas/field.h"

#include "util/Calendar.h"
#include "grid/IceMesh.h"

namespace icemodel {

/// A source of forcing records at discrete times, on the mesh nodes, in model units:
///   Tair (K), Qa (kg/kg), uatm, vatm (m/s, grid frame), flw (W/m^2), frain, fsnow (kg/m^2/s),
///   either fsw (total downward shortwave, W/m^2) or swvdr, swvdf, swidr, swidf,
///   sst (C), sss (ppt), frzmlt (W/m^2), uocn, vocn (m/s, grid frame), and optionally
///   zlvl (m), rhoa (kg/m^3), potT (K), ss_tltx, ss_tlty (sea-surface slope),
///   or fprecip (total precipitation, kg/m^2/s) instead of frain and fsnow.
/// A source fills the fields it has; Forcing derives the others.
class ForcingSource {
 public:
  virtual ~ForcingSource() = default;
  /// Latest record time <= t (throws if none)
  virtual Time previous(Time t) const = 0;
  /// Earliest record time > t (throws if none)
  virtual Time next(Time t) const = 0;
  /// Fill the fields of out that the source has at record time t; returns their names
  virtual std::vector<std::string> read(Time t, atlas::FieldSet & out) const = 0;
};

/// Constant forcing (tests, idealised runs): one value per field, every node, every time.
class ConstantForcing : public ForcingSource {
 public:
  explicit ConstantForcing(const std::map<std::string, double> & values) : values_(values) {}
  Time previous(Time t) const override { return t - (t % 86400); }
  Time next(Time t) const override { return t - (t % 86400) + 86400; }
  std::vector<std::string> read(Time, atlas::FieldSet & out) const override;

 private:
  std::map<std::string, double> values_;
};

struct ForcingOptions {
  double pbot = 101325.0;   // lowest-level pressure for potT and rhoa (CICE NUOPC cap formulas)
  double zlvl = 10.0;       // lowest-level height (m) when the source has none
  /// visible direct, visible diffuse, near-IR direct, near-IR diffuse fractions of fsw
  double swFractions[4] = {0.28, 0.24, 0.31, 0.17};
  bool interpolate = true;  // linear in time between records (false: previous record)
  /// fields taken from the previous record even when interpolating (JRA55: the fluxes are
  /// 3-hour means, not interpolated)
  std::vector<std::string> hold;
  /// "nuopc": potT and rhoa from pbot (CICE NUOPC cap); "cice standalone": potT = Tair and
  /// rhoa = rhoaConstant, as in CICE's prepare_forcing and init_flux
  std::string convention = "nuopc";
  double rhoaConstant = 1.3;
  /// CICE JRA55_data: Tair = min(Tair, Tffresh + 0.1) where aice > 0.1 (needs aice)
  bool capTairOverIce = false;
  /// fprecip is snow below Tffresh, rain at or above it (CICE prepare_forcing)
  double Tffresh = 273.15;
  /// sst = freezing temperature of sss (Icepack's tfrz_option), as standalone CICE keeps it
  /// after a restart without a mixed layer; applied by IceStepper
  bool sstAtFreezing = false;
  /// forcing of a substep [t, t + dt] evaluated at t + dt, as in standalone CICE (the calendar
  /// is advanced before get_forcing_atmo); applied by IceStepper. Default: at t.
  bool atStepEnd = false;
};

/// Forcing at any time from a source: linear interpolation between the two records that bracket
/// the time, then derived fields (shortwave bands, wind speed, potT, rhoa, zlvl, tilt).
class Forcing {
 public:
  Forcing(const IceMesh &, std::shared_ptr<const ForcingSource>, const ForcingOptions &);

  /// The model's forcing fields (names()), at time t, on every node. aice (node field, total
  /// ice area) is needed for capTairOverIce.
  void evaluate(Time t, atlas::FieldSet & out, const atlas::Field * aice = nullptr);
  /// A FieldSet with every forcing field
  atlas::FieldSet createFields() const;
  static const std::vector<std::string> & names();
  const ForcingOptions & options() const { return options_; }

 private:
  struct Record {
    Time time = 0;
    bool valid = false;
    atlas::FieldSet fields;
    std::vector<std::string> present;
  };
  void load(Time t, Record & rec);

  const IceMesh & mesh_;
  std::shared_ptr<const ForcingSource> source_;
  ForcingOptions options_;
  Record r0_, r1_;
};

}  // namespace icemodel
