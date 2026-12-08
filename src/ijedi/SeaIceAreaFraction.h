#pragma once

#include <string>

#include "atlas/field/FieldSet.h"
#include "atlas/functionspace/FunctionSpace.h"
#include "oops/util/parameters/RequiredParameter.h"
#include "vader/RecipeBase.h"

namespace icemodel {

class SeaIceAreaFraction_AParameters : public vader::RecipeParametersBase {
  OOPS_CONCRETE_PARAMETERS(SeaIceAreaFraction_AParameters, RecipeParametersBase)
 public:
  oops::RequiredParameter<std::string> name{"recipe name", this};
};

/// VADER recipe: the total sea-ice concentration sea_ice_area_fraction = sum over the categories
/// of sea_ice_category<k>_area_fraction (CICE's aice from aicen), with its TL and adjoint. The
/// number of categories is the geometry's ("sea ice categories", 5 if absent). Used through a
/// `vader custom cookbook` so that sea-ice concentration obs (Identity operator on
/// sea_ice_area_fraction) see the per-category State.
class SeaIceAreaFraction_A : public vader::RecipeBase {
 public:
  static const char Name[];
  typedef SeaIceAreaFraction_AParameters Parameters_;
  SeaIceAreaFraction_A(const Parameters_ &, const vader::VaderConfigVars &);
  bool hasTLAD() const override { return true; }
  std::string name() const override { return Name; }
  oops::Variable product() const override;
  oops::Variables ingredients() const override;
  size_t productLevels(const atlas::FieldSet &) const override { return 1; }
  atlas::FunctionSpace productFunctionSpace(const atlas::FieldSet &) const override;
  void executeNL(atlas::FieldSet &) override;
  void executeTL(atlas::FieldSet &, const atlas::FieldSet &) override;
  void executeAD(atlas::FieldSet &, const atlas::FieldSet &) override;

 private:
  int ncat_;
};

/// Adds SeaIceAreaFraction_A to VADER's recipe factory
void registerIceRecipes();

}  // namespace icemodel
