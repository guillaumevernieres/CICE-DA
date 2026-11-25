#include "ForcingReaderMOM6.h"

#include <cmath>
#include <set>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "eckit/exception/Exceptions.h"
#include "oops/util/Logger.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Io/cice/IoCICE.h"

namespace icemodel {

namespace {
// Saturation specific humidity (kg/kg) at T (K), over ice below 0 C, at pressure p (Pa)
double qsat(double T, double p) {
  const double tc = T - 273.15;
  const double e = tc < 0.0 ? 611.2 * std::exp(21.875 * tc / (tc + 265.5))
                            : 611.2 * std::exp(17.67 * tc / (tc + 243.5));
  return 0.622 * e / (p - 0.378 * e);
}
}  // namespace

eckit::LocalConfiguration ForcingReaderMOM6::gfsHistoryFields() {
  eckit::LocalConfiguration f;
  auto spec = [](const std::string & var, double scale, double offset, const std::string & div,
                 double minDiv) {
    eckit::LocalConfiguration c;
    c.set("variable", var);
    if (scale != 1.0) c.set("scale", scale);
    if (offset != 0.0) c.set("offset", offset);
    if (!div.empty()) {
      c.set("divide by", div);
      c.set("minimum divisor", minDiv);
    }
    return c;
  };
  // CICE history units: Tair C, Qref g/kg (ice-area weighted), snow_ai and rain_ai cm/day of
  // water (ice-area weighted): kg/m^2/s = cm/day * rhofresh / (100 * 86400)
  const double cmPerDay = 1000.0 / 8.64e6;
  f.set("Tair", spec("Tair_h", 1.0, 273.15, "", 0.0));
  f.set("Qa", spec("Qref_h", 1.0e-3, 0.0, "aice_h", 0.05));
  f.set("uatm", spec("uatm_h", 1.0, 0.0, "", 0.0));
  f.set("vatm", spec("vatm_h", 1.0, 0.0, "", 0.0));
  f.set("flw", spec("flwdn_h", 1.0, 0.0, "", 0.0));
  f.set("fsw", spec("fswdn_h", 1.0, 0.0, "", 0.0));
  f.set("fsnow", spec("snow_ai_h", cmPerDay, 0.0, "aice_h", 1.0e-3));
  f.set("frain", spec("rain_ai_h", cmPerDay, 0.0, "aice_h", 1.0e-3));
  f.set("sst", spec("sst_h", 1.0, 0.0, "", 0.0));
  f.set("sss", spec("sss_h", 1.0, 0.0, "", 0.0));
  f.set("frzmlt", spec("frzmlt_h", 1.0, 0.0, "", 0.0));
  f.set("uocn", spec("uocn_h", 1.0, 0.0, "", 0.0));
  f.set("vocn", spec("vocn_h", 1.0, 0.0, "", 0.0));
  return f;
}

ForcingReaderMOM6::ForcingReaderMOM6(const ijedi::Geometry & geom, const IceMesh & mesh,
                                     const eckit::LocalConfiguration & conf)
    : geom_(geom), mesh_(mesh) {
  datapath_ = conf.getString("datapath", ".");
  if (conf.has("files")) {
    for (const auto & f : conf.getSubConfigurations("files")) {
      files_[parseIso(f.getString("date"))] = f.getString("file");
    }
  } else {
    pattern_ = conf.getString("file pattern");
    first_ = parseIso(conf.getString("first"));
    interval_ = conf.getInt("interval");
  }
  const eckit::LocalConfiguration fields =
      conf.has("fields") ? conf.getSubConfiguration("fields") : gfsHistoryFields();
  for (const auto & name : fields.keys()) {
    const eckit::LocalConfiguration c = fields.getSubConfiguration(name);
    FieldSpec s;
    s.variable = c.getString("variable");
    s.scale = c.getDouble("scale", 1.0);
    s.offset = c.getDouble("offset", 0.0);
    s.divisor = c.getString("divide by", "");
    s.minDivisor = c.getDouble("minimum divisor", 1.0e-6);
    fields_[name] = s;
  }
}

Time ForcingReaderMOM6::previous(Time t) const {
  if (!files_.empty()) {
    auto it = files_.upper_bound(t);
    if (it == files_.begin()) {
      throw eckit::UserError("ForcingReaderMOM6: no forcing at or before " + toIso(t), Here());
    }
    return (--it)->first;
  }
  if (t < first_) throw eckit::UserError("ForcingReaderMOM6: no forcing before " + toIso(t), Here());
  return first_ + ((t - first_) / interval_) * interval_;
}

Time ForcingReaderMOM6::next(Time t) const {
  if (!files_.empty()) {
    const auto it = files_.upper_bound(t);
    if (it == files_.end()) {
      throw eckit::UserError("ForcingReaderMOM6: no forcing after " + toIso(t), Here());
    }
    return it->first;
  }
  return previous(t) + interval_;
}

std::string ForcingReaderMOM6::fileFor(Time t) const {
  if (!files_.empty()) return files_.at(t);
  return formatTime(pattern_, t);
}

std::vector<std::string> ForcingReaderMOM6::read(Time t, atlas::FieldSet & out) const {
  const std::string file = fileFor(t);
  oops::Log::info() << "ForcingReaderMOM6: " << toIso(t) << " from " << datapath_ << "/" << file
                    << std::endl;
  // one field per history variable (shared divisors read once)
  std::set<std::string> vars;
  for (const auto & kv : fields_) {
    if (!out.has(kv.first)) continue;
    vars.insert(kv.second.variable);
    if (!kv.second.divisor.empty()) vars.insert(kv.second.divisor);
  }
  const atlas::functionspace::NodeColumns nodes(geom_.functionSpace());
  atlas::FieldSet raw;
  eckit::LocalConfiguration names;
  for (const auto & v : vars) {
    raw.add(nodes.createField<double>(atlas::option::name(v) | atlas::option::levels(1)));
    names.set(v, v);
  }
  eckit::LocalConfiguration conf;
  conf.set("filetype", "cice");
  conf.set("datapath", datapath_);
  conf.set("restart_file", file);
  ijedi::IoCICEParameters params;
  params.deserialize(conf);
  // history names are not i-JEDI field metadata: names passed to IoCICE::read directly
  ijedi::IoCICE(geom_, params).read(raw, names, eckit::LocalConfiguration());

  auto clean = [](double x) { return std::abs(x) >= 1.0e29 ? 0.0 : x; };
  std::vector<std::string> present;
  const idx_t nn = mesh_.nNodes();
  for (const auto & kv : fields_) {
    if (!out.has(kv.first)) continue;
    const FieldSpec & s = kv.second;
    const auto src = atlas::array::make_view<const double, 2>(raw.field(s.variable));
    auto dst = atlas::array::make_view<double, 2>(out.field(kv.first));
    for (idx_t n = 0; n < nn; ++n) {
      double x = clean(src(n, 0)) * s.scale + s.offset;
      if (!s.divisor.empty()) {
        const double d = clean(atlas::array::make_view<const double, 2>(raw.field(s.divisor))(n, 0));
        x = d >= s.minDivisor ? x / d : 0.0;
      }
      dst(n, 0) = x;
    }
    present.push_back(kv.first);
  }
  // humidity where the history has none (no ice): 90 % of saturation at the air temperature
  if (out.has("Qa") && out.has("Tair") && fields_.count("Qa") && fields_.count("Tair")
      && !fields_.at("Qa").divisor.empty()) {
    const FieldSpec & s = fields_.at("Qa");
    const auto d = atlas::array::make_view<const double, 2>(raw.field(s.divisor));
    auto qa = atlas::array::make_view<double, 2>(out.field("Qa"));
    const auto ta = atlas::array::make_view<const double, 2>(out.field("Tair"));
    for (idx_t n = 0; n < nn; ++n) {
      if (clean(d(n, 0)) < s.minDivisor && ta(n, 0) > 100.0) qa(n, 0) = 0.9 * qsat(ta(n, 0), 101325.0);
    }
  }
  return present;
}

}  // namespace icemodel
