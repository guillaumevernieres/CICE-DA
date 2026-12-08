#pragma once

#include <string>
#include <utility>
#include <vector>

#include "atlas/field.h"

#include "state/IceState.h"

namespace oops {
class Variables;
}

namespace icemodel {

/// Mapping between the i-JEDI sea-ice State fields (FieldsMetadataMarine.h) and the IceState:
///   sea_ice_category<k>_area_fraction        aicen(k)
///   sea_ice_category<k>_volume               vicen(k)
///   sea_ice_snow_category<k>_volume          vsnon(k)
///   sea_ice_category<k>_surface_temperature  Tsfcn(k)
///   sea_ice_category<k>_pond_area_fraction   apnd(k)
///   sea_ice_category<k>_pond_depth           hpnd(k)
///   sea_ice_category<k>_pond_lid_thickness   ipnd(k)
///   sea_ice_category<k>_enthalpy             qice(k, layers)
///   sea_ice_category<k>_ice_salinity         sice(k, layers)
///   sea_ice_snow_category<k>_enthalpy        qsno(k, layers)
/// Both live on the nodes of the geometry's function space, levels top-down.
class StateMapper {
 public:
  explicit StateMapper(const IceDims & dims) : dims_(dims) {}

  /// Names of the State variables the model needs
  std::vector<std::string> variableNames() const;
  /// Names of the IceState fields the State holds
  std::vector<std::string> iceFieldNames() const;
  /// With partial, the State fields that are absent leave their slots of `ice` unchanged (an
  /// increment holding only some of the variables); otherwise a missing field is an error.
  void toIce(const atlas::FieldSet & state, IceState & ice, bool partial = false) const;
  void fromIce(const IceState & ice, atlas::FieldSet & state) const;
  /// CICE restart variable and category (0-based) of every level of a State field
  std::vector<std::pair<std::string, int>> ciceTargets(const std::string & jediName) const;

 private:
  struct Map {
    std::string jedi;
    std::string ice;
    int category;  // 0-based
    int nlayers;   // 1 for single-level quantities
  };
  std::vector<Map> maps() const;
  IceDims dims_;
};

}  // namespace icemodel
