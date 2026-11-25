#include "IceModel.h"

#include <map>

#include "eckit/config/Configuration.h"
#include "eckit/exception/Exceptions.h"
#include "mist/base/ModelAuxControl.h"
#include "oops/util/DateTime.h"
#include "oops/util/Logger.h"
#include "oops/util/Timer.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"
#include "ijedi/State/State.h"

#include "CiceDynRestart.h"
#include "ForcingReaderMOM6.h"
#include "IceMeshFromGeometry.h"

namespace icemodel {

namespace {
Time toTime(const util::DateTime & dt) { return parseIso(dt.toString()); }
}  // namespace

// -------------------------------------------------------------------------------------------------
IceModel::IceModel(const ijedi::Geometry & geom, const eckit::Configuration & conf)
    : geom_(geom) {
  params_.deserialize(conf);
  tstep_ = params_.tstep.value();
  const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom_);

  config_.dims.ncat = mom6.nSeaIceCategories();
  config_.dims.nilyr = mom6.nSeaIceLayers();
  config_.dims.nslyr = mom6.nSnowLayers();
  const IcepackParameters & ip = params_.icepack.value();
  config_.dt = ip.dt.value();
  config_.namelist = Namelist(ip.namelist.value());
  config_.thermodynamics = ip.thermodynamics.value();
  config_.ridging = ip.ridging.value();
  const Namelist & nml = config_.namelist;
  config_.gridIce = nml.getString("grid_ice", "B");
  for (const auto & dim : {std::make_pair("ncat", config_.dims.ncat),
                           std::make_pair("nilyr", config_.dims.nilyr),
                           std::make_pair("nslyr", config_.dims.nslyr)}) {
    if (nml.has(dim.first) && nml.getInt(dim.first, 0) != dim.second) {
      throw eckit::UserError(std::string("IceModel: ice_in ") + dim.first + " differs from the "
                             "geometry's", Here());
    }
  }
  if (std::abs(tstep_.toSeconds() / config_.dt - std::round(tstep_.toSeconds() / config_.dt))
      > 1.0e-9) {
    throw eckit::UserError("IceModel: tstep must be a multiple of icepack.dt", Here());
  }

  // dynamics: rheology from the YAML, rheology parameters from ice_in (CICE dynamics_nml)
  const DynamicsParameters & dp = params_.dynamics.value();
  DynamicsConfig & dc = config_.dynamics;
  const std::string rheology = dp.rheology.value();
  if (rheology == "free drift") {
    dc.rheology = DynamicsConfig::Rheology::freeDrift;
  } else if (rheology == "mevp") {
    dc.rheology = DynamicsConfig::Rheology::mevp;
  } else if (rheology == "none") {
    dc.rheology = DynamicsConfig::Rheology::none;
  } else {
    throw eckit::UserError("IceModel: unknown rheology " + rheology, Here());
  }
  dc.mevpIterations = dp.mevp.value().iterations.value();
  dc.alpha = dp.mevp.value().alpha.value();
  dc.beta = dp.mevp.value().beta.value();
  dc.freeDriftIterations = dp.freeDriftIterations.value();
  dc.tilt = dp.tilt.value();
  dc.eYieldCurve = nml.getDouble("e_yieldcurve", dc.eYieldCurve);
  dc.ePlasticPot = nml.getDouble("e_plasticpot", dc.ePlasticPot);
  dc.Ktens = nml.getDouble("ktens", dc.Ktens);
  dc.dynAreaMin = nml.getDouble("dyn_area_min", dc.dynAreaMin);
  dc.dynMassMin = nml.getDouble("dyn_mass_min", dc.dynMassMin);
  dc.deltaMin = nml.getDouble("deltaminevp", dc.deltaMin);
  config_.transport.scheme = params_.transport.value();
  config_.transport.maxCourant = params_.maxCourant.value();
  if (nml.getInt("kridge", 1) == 0) config_.ridging = false;

  // what the CICE run does differently (reported, not silently changed)
  if (nml.getInt("kdyn", 1) == 1 && dc.rheology == DynamicsConfig::Rheology::mevp
      && !nml.getBool("revised_evp", false)) {
    oops::Log::warning() << "IceModel: the CICE run uses standard EVP (kdyn = 1, revised_evp = "
                         << ".false., ndte = " << nml.getInt("ndte", 0) << "); this model uses "
                         << "mEVP with " << dc.mevpIterations << " iterations" << std::endl;
  }
  if (nml.getString("advection", "remap") != "upwind" && config_.transport.scheme == "upwind") {
    oops::Log::warning() << "IceModel: the CICE run uses advection = '"
                         << nml.getString("advection", "remap") << "'; this model uses upwind"
                         << std::endl;
  }
  if (nml.getString("ssh_stress", "geostrophic") != dc.tilt) {
    oops::Log::warning() << "IceModel: the CICE run uses ssh_stress = '"
                         << nml.getString("ssh_stress", "geostrophic") << "'; this model uses "
                         << "tilt: " << dc.tilt << std::endl;
  }

  const AtmosphereParameters & ap = params_.atmosphere.value();
  config_.pbot = ap.pbot.value();
  config_.zlvl = ap.zlvl.value();

  mesh_ = iceMeshFromGeometry(geom_);
  mapper_ = std::make_unique<StateMapper>(config_.dims);
  ice_ = std::make_unique<IceState>(*mesh_, config_.dims);

  // forcing
  const eckit::LocalConfiguration fconf = params_.forcing.value();
  std::shared_ptr<const ForcingSource> source;
  if (fconf.has("constant")) {
    std::map<std::string, double> values;
    const eckit::LocalConfiguration c = fconf.getSubConfiguration("constant");
    for (const auto & k : c.keys()) values[k] = c.getDouble(k);
    source = std::make_shared<ConstantForcing>(values);
  } else {
    source = std::make_shared<ForcingReaderMOM6>(geom_, *mesh_, fconf);
  }
  ForcingOptions fo;
  fo.pbot = config_.pbot;
  fo.zlvl = config_.zlvl;
  fo.interpolate = ap.interpolate.value();
  stepper_ = std::make_unique<IceStepper>(*mesh_, config_, source, fo);

  vars_ = oops::Variables(mapper_->variableNames());
  oops::Log::info() << *this << std::endl;
}

IceModel::~IceModel() = default;

// -------------------------------------------------------------------------------------------------
void IceModel::initialize(ijedi::State & xx) const {
  util::Timer timer(classname(), "initialize");
  if (!initialized_) {
    if (params_.restart.value() != boost::none) {
      std::vector<std::string> vars;
      if (params_.restartVariables.value() != boost::none) vars = *params_.restartVariables.value();
      CiceDynRestart(geom_, *params_.restart.value(), vars).read(*ice_);
    }
    mapper_->toIce(xx.fieldSet(), *ice_);
    stepper_->initialize(*ice_, toTime(xx.validTime()));
    initialized_ = true;
    oops::Log::info() << "IceModel initial budget: " << stepper_->budget(*ice_).str()
                      << std::endl;
  }
}

void IceModel::step(ijedi::State & xx, const mist::ModelAuxControl &) const {
  util::Timer timer(classname(), "step");
  mapper_->toIce(xx.fieldSet(), *ice_);
  stepper_->step(*ice_, toTime(xx.validTime()), tstep_.toSeconds());
  mapper_->fromIce(*ice_, xx.fieldSet());
  xx.updateTime(tstep_);
  oops::Log::info() << "IceModel " << xx.validTime() << ": " << stepper_->budget(*ice_).str()
                    << std::endl;
}

void IceModel::finalize(ijedi::State &) const {}

void IceModel::writeRestart(const eckit::LocalConfiguration & io) const {
  std::vector<std::string> vars;
  if (params_.restartVariables.value() != boost::none) vars = *params_.restartVariables.value();
  CiceDynRestart(geom_, io, vars).write(*ice_);
}

Budget IceModel::budget() const { return stepper_->budget(*ice_); }

void IceModel::print(std::ostream & os) const {
  const char * rh[] = {"none", "free drift", "mevp"};
  os << classname() << ": tstep " << tstep_ << ", Icepack dt " << config_.dt << " s, "
     << config_.dims.ncat << " categories, " << config_.dims.nilyr << " ice layers, "
     << config_.dims.nslyr << " snow layers, rheology "
     << rh[static_cast<int>(config_.dynamics.rheology)] << ", transport "
     << config_.transport.scheme << ", grid_ice " << config_.gridIce;
}

}  // namespace icemodel
