#pragma once

#include <map>
#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"

#include "forcing/Forcing.h"

namespace ijedi {
class Geometry;
}

namespace icemodel {

/// Forcing records from CICE history files on the MOM6 grid (one time per file), read with
/// i-JEDI's cice io: each task reads its MOM6 block, which is scattered to its nodes and
/// halo-exchanged.
///
/// Configuration:
///   datapath: directory of the files
///   files: [{date: 2026-05-03T21:00:00Z, file: gdas.t18z.inst.f003.nc}, ...]
///     or  file pattern: "iceh_03h.%Y-%m-%d-%s.nc", first: <date>, interval: <seconds>
///   fields:          # model forcing name -> history variable and conversion
///     Tair:  {variable: Tair_h, offset: 273.15}
///     Qa:    {variable: Qref_h, scale: 1.0e-3, divide by: aice_h, minimum divisor: 0.05}
///     fsnow: {variable: snow_ai_h, scale: 1.1574074e-4, divide by: aice_h}
///     ...
/// value = (variable * scale + offset) [/ divisor]; where the divisor is below its minimum
/// (no ice), the value is 0, except Qa which falls back to 90 % of saturation at Tair.
/// _FillValue (|x| >= 1e29) becomes 0.
class ForcingReaderMOM6 : public ForcingSource {
 public:
  ForcingReaderMOM6(const ijedi::Geometry &, const IceMesh &, const eckit::LocalConfiguration &);
  Time previous(Time t) const override;
  Time next(Time t) const override;
  std::vector<std::string> read(Time t, atlas::FieldSet & out) const override;

  /// Field map of the CICE history written by the GFS (instantaneous 3-hourly _h fields)
  static eckit::LocalConfiguration gfsHistoryFields();

 private:
  struct FieldSpec {
    std::string variable;
    double scale = 1.0;
    double offset = 0.0;
    std::string divisor;
    double minDivisor = 1.0e-6;
  };
  std::string fileFor(Time t) const;

  const ijedi::Geometry & geom_;
  const IceMesh & mesh_;
  std::string datapath_;
  std::map<Time, std::string> files_;
  std::string pattern_;
  Time first_ = 0;
  Time interval_ = 0;
  std::map<std::string, FieldSpec> fields_;
};

}  // namespace icemodel
