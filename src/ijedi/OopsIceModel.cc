#include "OopsIceModel.h"

namespace icemodel {

void registerIceModels() {
  static oops::ModelMaker<ijedi::Traits, IceModelOops> makerModel("IceModel");
  static oops::LinearModelMaker<ijedi::Traits, IceTlmOops> makerLinearModel("IceTLM");
}

}  // namespace icemodel
