#include "SeaIceAreaFraction.h"

#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/field.h"
#include "oops/base/Variables.h"

namespace icemodel {

namespace {
const char kProduct[] = "sea_ice_area_fraction";
std::string category(int k) { return "sea_ice_category" + std::to_string(k + 1) + "_area_fraction"; }
}  // namespace

const char SeaIceAreaFraction_A::Name[] = "SeaIceAreaFraction_A";

SeaIceAreaFraction_A::SeaIceAreaFraction_A(const Parameters_ &,
                                           const vader::VaderConfigVars & configVariables)
    : ncat_(configVariables.getInt("sea ice categories", 5)) {}

oops::Variable SeaIceAreaFraction_A::product() const { return oops::Variable{kProduct}; }

oops::Variables SeaIceAreaFraction_A::ingredients() const {
  std::vector<std::string> names;
  for (int k = 0; k < ncat_; ++k) names.push_back(category(k));
  return oops::Variables(names);
}

atlas::FunctionSpace SeaIceAreaFraction_A::productFunctionSpace(
    const atlas::FieldSet & fset) const {
  return fset.field(category(0)).functionspace();
}

void SeaIceAreaFraction_A::executeNL(atlas::FieldSet & fset) {
  auto a = atlas::array::make_view<double, 2>(fset.field(kProduct));
  for (atlas::idx_t n = 0; n < a.shape(0); ++n) a(n, 0) = 0.0;
  for (int k = 0; k < ncat_; ++k) {
    const auto ak = atlas::array::make_view<const double, 2>(fset.field(category(k)));
    for (atlas::idx_t n = 0; n < a.shape(0); ++n) a(n, 0) += ak(n, 0);
  }
}

void SeaIceAreaFraction_A::executeTL(atlas::FieldSet & fset, const atlas::FieldSet &) {
  executeNL(fset);  // linear
}

void SeaIceAreaFraction_A::executeAD(atlas::FieldSet & fset, const atlas::FieldSet &) {
  auto a = atlas::array::make_view<double, 2>(fset.field(kProduct));
  for (int k = 0; k < ncat_; ++k) {
    auto ak = atlas::array::make_view<double, 2>(fset.field(category(k)));
    for (atlas::idx_t n = 0; n < a.shape(0); ++n) ak(n, 0) += a(n, 0);
  }
  for (atlas::idx_t n = 0; n < a.shape(0); ++n) a(n, 0) = 0.0;
}

void registerIceRecipes() {
  static vader::RecipeMaker<SeaIceAreaFraction_A> maker(SeaIceAreaFraction_A::Name);
}

}  // namespace icemodel
