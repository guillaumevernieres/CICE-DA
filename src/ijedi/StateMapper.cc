#include "StateMapper.h"

#include <algorithm>
#include <cstdio>
#include <map>

#include "atlas/array.h"
#include "eckit/exception/Exceptions.h"

namespace icemodel {

std::vector<StateMapper::Map> StateMapper::maps() const {
  std::vector<Map> m;
  for (int k = 0; k < dims_.ncat; ++k) {
    const std::string ice = "sea_ice_category" + std::to_string(k + 1);
    const std::string snow = "sea_ice_snow_category" + std::to_string(k + 1);
    m.push_back({ice + "_area_fraction", "aicen", k, 1});
    m.push_back({ice + "_volume", "vicen", k, 1});
    m.push_back({snow + "_volume", "vsnon", k, 1});
    m.push_back({ice + "_surface_temperature", "Tsfcn", k, 1});
    m.push_back({ice + "_pond_area_fraction", "apnd", k, 1});
    m.push_back({ice + "_pond_depth", "hpnd", k, 1});
    m.push_back({ice + "_pond_lid_thickness", "ipnd", k, 1});
    m.push_back({ice + "_enthalpy", "qice", k, dims_.nilyr});
    m.push_back({ice + "_ice_salinity", "sice", k, dims_.nilyr});
    m.push_back({snow + "_enthalpy", "qsno", k, dims_.nslyr});
  }
  return m;
}

std::vector<std::string> StateMapper::variableNames() const {
  std::vector<std::string> names;
  for (const auto & m : maps()) names.push_back(m.jedi);
  return names;
}

std::vector<std::string> StateMapper::iceFieldNames() const {
  std::vector<std::string> names;
  for (const auto & m : maps()) {
    if (std::find(names.begin(), names.end(), m.ice) == names.end()) names.push_back(m.ice);
  }
  return names;
}

std::vector<std::pair<std::string, int>> StateMapper::ciceTargets(
    const std::string & jediName) const {
  static const std::map<std::string, std::string> cice = {
      {"aicen", "aicen"}, {"vicen", "vicen"}, {"vsnon", "vsnon"}, {"Tsfcn", "Tsfcn"},
      {"apnd", "apnd"},   {"hpnd", "hpnd"},   {"ipnd", "ipnd"},   {"qice", "qice"},
      {"sice", "sice"},   {"qsno", "qsno"}};
  for (const auto & m : maps()) {
    if (m.jedi != jediName) continue;
    std::vector<std::pair<std::string, int>> t;
    if (m.nlayers == 1 && m.ice != "qsno") {
      t.emplace_back(cice.at(m.ice), m.category);
    } else {
      for (int l = 0; l < m.nlayers; ++l) {
        char lll[8];
        std::snprintf(lll, sizeof(lll), "%03d", l + 1);
        t.emplace_back(cice.at(m.ice) + lll, m.category);
      }
    }
    return t;
  }
  throw eckit::UserError("StateMapper: " + jediName + " is not a sea-ice State field", Here());
}

void StateMapper::toIce(const atlas::FieldSet & state, IceState & ice, bool partial) const {
  for (const auto & m : maps()) {
    if (!state.has(m.jedi)) {
      if (partial) continue;
      throw eckit::UserError("StateMapper: the State has no " + m.jedi, Here());
    }
    const auto src = atlas::array::make_view<const double, 2>(state.field(m.jedi));
    auto dst = atlas::array::make_view<double, 2>(ice.field(m.ice));
    if (src.shape(1) != m.nlayers) {
      throw eckit::UserError("StateMapper: " + m.jedi + " has " + std::to_string(src.shape(1))
                             + " levels, expected " + std::to_string(m.nlayers), Here());
    }
    for (idx_t n = 0; n < src.shape(0); ++n) {
      for (int l = 0; l < m.nlayers; ++l) dst(n, m.category * m.nlayers + l) = src(n, l);
    }
  }
}

void StateMapper::fromIce(const IceState & ice, atlas::FieldSet & state) const {
  for (const auto & m : maps()) {
    if (!state.has(m.jedi)) continue;
    const auto src = atlas::array::make_view<const double, 2>(ice.field(m.ice));
    auto dst = atlas::array::make_view<double, 2>(state.field(m.jedi));
    for (idx_t n = 0; n < dst.shape(0); ++n) {
      for (int l = 0; l < m.nlayers; ++l) dst(n, l) = src(n, m.category * m.nlayers + l);
    }
  }
}

}  // namespace icemodel
