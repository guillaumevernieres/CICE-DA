#include "forcing/Forcing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atlas/array.h"

namespace icemodel {

namespace {
// Fields a source may provide (before derivation)
const std::vector<std::string> & sourceNames() {
  static const std::vector<std::string> names = {
      "Tair", "Qa", "uatm", "vatm", "flw", "frain", "fsnow", "fsw", "swvdr", "swvdf", "swidr",
      "swidf", "sst", "sss", "frzmlt", "uocn", "vocn", "zlvl", "rhoa", "potT", "ss_tltx",
      "ss_tlty", "fprecip"};
  return names;
}
bool contains(const std::vector<std::string> & v, const std::string & s) {
  return std::find(v.begin(), v.end(), s) != v.end();
}
}  // namespace

// -------------------------------------------------------------------------------------------------
std::vector<std::string> ConstantForcing::read(Time, atlas::FieldSet & out) const {
  std::vector<std::string> present;
  for (const auto & kv : values_) {
    if (!out.has(kv.first)) continue;
    auto v = atlas::array::make_view<double, 2>(out.field(kv.first));
    v.assign(kv.second);
    present.push_back(kv.first);
  }
  return present;
}

// -------------------------------------------------------------------------------------------------
const std::vector<std::string> & Forcing::names() {
  static const std::vector<std::string> names = {
      "zlvl", "uatm", "vatm", "wind", "potT", "Tair", "Qa", "rhoa", "frain", "fsnow", "flw",
      "swvdr", "swvdf", "swidr", "swidf", "sst", "sss", "frzmlt", "uocn", "vocn", "ss_tltx",
      "ss_tlty"};
  return names;
}

Forcing::Forcing(const IceMesh & mesh, std::shared_ptr<const ForcingSource> source,
                 const ForcingOptions & options)
    : mesh_(mesh), source_(std::move(source)), options_(options) {
  if (options_.convention != "nuopc" && options_.convention != "cice standalone") {
    throw std::runtime_error("Forcing: unknown convention " + options_.convention);
  }
}

atlas::FieldSet Forcing::createFields() const {
  atlas::FieldSet fs;
  for (const auto & n : names()) fs.add(mesh_.createField(n, 1));
  return fs;
}

void Forcing::load(Time t, Record & rec) {
  if (rec.valid && rec.time == t) return;
  if (rec.fields.size() == 0) {
    for (const auto & n : sourceNames()) rec.fields.add(mesh_.createField(n, 1));
  }
  for (const auto & n : sourceNames()) {
    atlas::array::make_view<double, 2>(rec.fields.field(n)).assign(0.0);
  }
  rec.present = source_->read(t, rec.fields);
  rec.time = t;
  rec.valid = true;
}

// -------------------------------------------------------------------------------------------------
void Forcing::evaluate(Time t, atlas::FieldSet & out, const atlas::Field * aice) {
  const Time t0 = source_->previous(t);
  // reuse the loaded records when the bracket moves forward by one record
  if (r1_.valid && r1_.time == t0 && !(r0_.valid && r0_.time == t0)) std::swap(r0_, r1_);
  load(t0, r0_);
  double w1 = 0.0;
  if (options_.interpolate && t != t0) {
    const Time t1 = source_->next(t0);
    load(t1, r1_);
    w1 = static_cast<double>(t - t0) / static_cast<double>(t1 - t0);
  }
  const double w0 = 1.0 - w1;
  const idx_t nn = mesh_.nNodes();

  auto has = [&](const std::string & name) { return contains(r0_.present, name); };
  auto value = [&](const std::string & name, idx_t n) {
    const double a = atlas::array::make_view<const double, 2>(r0_.fields.field(name))(n, 0);
    if (w1 == 0.0 || contains(options_.hold, name)) return a;
    const double b = atlas::array::make_view<const double, 2>(r1_.fields.field(name))(n, 0);
    return w0 * a + w1 * b;
  };
  auto view = [&](const std::string & name) {
    return atlas::array::make_view<double, 2>(out.field(name));
  };

  // fields passed through
  for (const std::string name : {"Tair", "Qa", "uatm", "vatm", "flw", "frain", "fsnow", "sst",
                                 "sss", "frzmlt", "uocn", "vocn", "ss_tltx", "ss_tlty"}) {
    auto v = view(name);
    if (!has(name)) {
      const bool required = name == "Tair" || name == "Qa" || name == "flw" || name == "sss"
                            || (name == "sst" && !options_.sstAtFreezing);
      if (required) {
        throw std::runtime_error("Forcing: the source has no " + name);
      }
      v.assign(0.0);
      continue;
    }
    for (idx_t n = 0; n < nn; ++n) v(n, 0) = value(name, n);
  }

  // CICE JRA55_data: air temperature capped over ice, before the rain/snow split
  if (options_.capTairOverIce) {
    if (aice == nullptr) throw std::runtime_error("Forcing: capTairOverIce needs aice");
    const auto a = atlas::array::make_view<const double, 2>(*aice);
    auto Tair = view("Tair");
    for (idx_t n = 0; n < nn; ++n) {
      if (a(n, 0) > 0.1) Tair(n, 0) = std::min(Tair(n, 0), options_.Tffresh + 0.1);
    }
  }

  // total precipitation: snow below Tffresh, rain otherwise (CICE prepare_forcing)
  if (has("fprecip")) {
    if (has("frain") || has("fsnow")) {
      throw std::runtime_error("Forcing: the source has fprecip and frain or fsnow");
    }
    auto Tair = view("Tair");
    auto frain = view("frain");
    auto fsnow = view("fsnow");
    for (idx_t n = 0; n < nn; ++n) {
      const double p = std::max(0.0, value("fprecip", n));
      const bool rain = Tair(n, 0) >= options_.Tffresh;
      frain(n, 0) = rain ? p : 0.0;
      fsnow(n, 0) = rain ? 0.0 : p;
    }
  }

  // shortwave bands
  const char * bands[4] = {"swvdr", "swvdf", "swidr", "swidf"};
  const bool hasBands = has("swvdr") && has("swvdf") && has("swidr") && has("swidf");
  if (!hasBands && !has("fsw")) throw std::runtime_error("Forcing: no shortwave in the source");
  for (int b = 0; b < 4; ++b) {
    auto v = view(bands[b]);
    for (idx_t n = 0; n < nn; ++n) {
      v(n, 0) = hasBands ? value(bands[b], n)
                         : std::max(0.0, options_.swFractions[b] * value("fsw", n));
    }
  }

  // derived atmosphere quantities (CICE NUOPC cap formulas when the atmosphere gives Sa_pbot)
  auto Tair = view("Tair");
  auto Qa = view("Qa");
  auto uatm = view("uatm");
  auto vatm = view("vatm");
  auto wind = view("wind");
  auto zlvl = view("zlvl");
  auto potT = view("potT");
  auto rhoa = view("rhoa");
  const double potFactor = std::pow(100000.0 / options_.pbot, 0.286);
  const bool standalone = options_.convention == "cice standalone";
  for (idx_t n = 0; n < nn; ++n) {
    wind(n, 0) = std::sqrt(uatm(n, 0) * uatm(n, 0) + vatm(n, 0) * vatm(n, 0));
    zlvl(n, 0) = has("zlvl") ? value("zlvl", n) : options_.zlvl;
    potT(n, 0) = has("potT") ? value("potT", n) : Tair(n, 0) * (standalone ? 1.0 : potFactor);
    if (has("rhoa")) {
      rhoa(n, 0) = value("rhoa", n);
    } else if (standalone) {
      rhoa(n, 0) = options_.rhoaConstant;
    } else {
      rhoa(n, 0) = Tair(n, 0) > 0.0
                       ? options_.pbot / (287.058 * (1.0 + 0.608 * Qa(n, 0)) * Tair(n, 0))
                       : 1.2;
    }
  }
}

}  // namespace icemodel
