// ice_var.x <app> <yaml>: oops applications on ijedi::Traits with the ice model registered.
//   var           oops::Variational (3D-Var, 4D-Var: model "IceModel", linear model "IceTLM")
//   hofx          oops::HofX4D (the observer of the 4D-Var, without minimization)
//   errortoolbox  saber::ErrorCovarianceToolbox (e.g. the diffusion calibration of B)
// As i-JEDI's ijedi.x, plus: the IceModel / IceTLM makers in oops' factories of ijedi::Traits,
// the VADER recipe SeaIceAreaFraction_A and the io "cice gather" (OopsIceModel.h).
#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "ijedi/Traits.h"

#include "oops/runs/HofX4D.h"
#include "oops/runs/Run.h"
#include "oops/runs/Variational.h"
#include "oops/util/Logger.h"

#include "saber/oops/ErrorCovarianceToolbox.h"
#include "saber/oops/instantiateCovarFactory.h"

#include "ufo/instantiateObsFilterFactory.h"
#include "ufo/instantiateObsLocFactory.h"
#include "ufo/ObsTraits.h"
#include "ufo/obslocalization/ObsLocalization.h"

#include "IoCiceGather.h"
#include "OopsIceModel.h"
#include "SeaIceAreaFraction.h"

int main(int argc, char ** argv) {
  ASSERT_MSG(argc >= 3, "Usage: " + std::string(argv[0]) + " var|hofx|errortoolbox <yaml>");
  std::string app = argv[1];
  for (char & c : app) c = std::tolower(c);
  argv[1] = argv[0];
  argv += 1;
  argc -= 1;

  oops::Run run(argc, argv);
  ufo::instantiateObsFilterFactory();
  ufo::instantiateObsLocFactory<ijedi::Traits::GeometryIterator>();
  saber::instantiateCovarFactory<ijedi::Traits>();
  icemodel::registerIceModels();
  icemodel::registerIceRecipes();
  icemodel::registerIceIo();

  std::map<std::string, std::function<std::unique_ptr<oops::Application>()>> apps;
  apps["var"] = []() {
    return std::make_unique<oops::Variational<ijedi::Traits, ufo::ObsTraits>>();
  };
  apps["hofx"] = []() {
    return std::make_unique<oops::HofX4D<ijedi::Traits, ufo::ObsTraits>>();
  };
  apps["errortoolbox"] = []() {
    return std::make_unique<saber::ErrorCovarianceToolbox<ijedi::Traits>>();
  };
  auto it = apps.find(app);
  ASSERT_MSG(it != apps.end(), "ice_var.x: unknown application " + app);
  return run.execute(*(it->second()));
}
