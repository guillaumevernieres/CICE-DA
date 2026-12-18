#include "IceModel.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>

#include "atlas/array.h"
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
#include "CiceRestartWriter.h"
#include "ForcingReaderMOM6.h"
#include "IceMeshFromGeometry.h"
#include "column/IcepackColumns.h"
#include "state/StateRepair.h"
#include "util/Timers.h"

namespace icemodel {

namespace {
Time toTime(const util::DateTime & dt) { return parseIso(dt.toString()); }

void copyAllFields(const IceState & from, IceState & to) {
  for (const auto & f : from.fields()) {
    const auto s = atlas::array::make_view<const double, 2>(f);
    auto d = atlas::array::make_view<double, 2>(to.field(f.name()));
    for (idx_t n = 0; n < s.shape(0); ++n) {
      for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
    }
  }
}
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
  config_.skipEmptyColumns = ip.skipEmpty.value();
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
  if (nml.getString("advection", "remap") != config_.transport.scheme
      && config_.transport.scheme != "none") {
    oops::Log::warning() << "IceModel: the CICE run uses advection = '"
                         << nml.getString("advection", "remap") << "'; this model uses "
                         << config_.transport.scheme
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

  // forcing, on the full grid (the stepper is built at initialize, on the subgrid if any)
  const eckit::LocalConfiguration fconf = params_.forcing.value();
  if (fconf.has("constant")) {
    std::map<std::string, double> values;
    const eckit::LocalConfiguration c = fconf.getSubConfiguration("constant");
    for (const auto & k : c.keys()) values[k] = c.getDouble(k);
    source_ = std::make_shared<ConstantForcing>(values);
  } else {
    source_ = std::make_shared<ForcingReaderMOM6>(geom_, *mesh_, fconf);
  }
  ForcingOptions & fo = forcingOptions_;
  fo.pbot = config_.pbot;
  fo.zlvl = config_.zlvl;
  fo.interpolate = ap.interpolate.value();
  fo.hold = ap.hold.value();
  fo.convention = ap.convention.value();
  fo.capTairOverIce = ap.capTairOverIce.value();
  fo.sstAtFreezing = ap.sstAtFreezing.value();
  fo.atStepEnd = ap.forcingAtStepEnd.value();
  const SubgridParameters & sp = params_.subgrid.value();
  if (sp.enabled.value() && sp.fringe.value() <= IceSubgrid::kEdgeReach) {
    throw eckit::UserError("IceModel: the subgrid fringe must be more than "
                           + std::to_string(IceSubgrid::kEdgeReach) + " cells", Here());
  }

  vars_ = oops::Variables(mapper_->variableNames());
  if (displacementEnabled()) dmap_ = std::make_unique<DisplacementMap>(*mesh_);
  const RepairParameters & rp = params_.repair.value();
  if (rp.enabled.value() && rp.firstGuess.value()) {
    // oops adds each outer loop's increment to the first guess with State += Increment: repair
    // that State, so the first guess oops carries is the state the model starts from
    ijedi::State::setPostIncrementHook([this](ijedi::State & xx) {
      atlas::FieldSet & fset = xx.fieldSet();
      const std::string a1 = "sea_ice_category1_area_fraction";
      if (!fset.has(a1) || fset[a1].shape(0) != mesh_->functionSpace().size()) return;
      const RepairReport r = repairFieldSet(fset);
      oops::Log::info() << "IceModel repair of the first guess at " << xx.validTime() << ": "
                        << r.str() << " (category values, halos included)" << std::endl;
    });
    hookSet_ = true;
  }
  oops::Log::info() << *this << std::endl;
}

IceModel::~IceModel() {
  if (hookSet_) ijedi::State::setPostIncrementHook(nullptr);
}

// -------------------------------------------------------------------------------------------------
void IceModel::initialize(ijedi::State & xx) const {
  util::Timer timer(classname(), "initialize");
  if (initialized_) {
    // a later forecast of the same model (oops runs the model several times, e.g. the outer
    // loop, the final evaluation and the tests of a 4D-Var): start again from the initial
    // variables outside the State, the State given here, on the same subgrid
    copyAllFields(*ice0_, *ice_);
    mapper_->toIce(xx.fieldSet(), *ice_);
    repair(xx);
    const Time t0 = toTime(xx.validTime());
    if (subgrid_) subgrid_->toSub().execute(ice_->fields(), iceSub_->fields());
    stepper_->initialize(work(), t0);
    oops::Log::info() << "IceModel restarted from " << xx.validTime() << ": "
                      << stepper_->budget(work()).str() << std::endl;
    checkSubgrid("restart " + xx.validTime().toString());
    firstStep_ = true;
    return;
  }
  {
    if (params_.restart.value() != boost::none) {
      std::vector<std::string> vars;
      if (params_.restartVariables.value() != boost::none) vars = *params_.restartVariables.value();
      CiceDynRestart(geom_, *params_.restart.value(), vars).read(*ice_);
    }
    ice0_ = std::make_unique<IceState>(*mesh_, config_.dims);
    copyAllFields(*ice_, *ice0_);
    mapper_->toIce(xx.fieldSet(), *ice_);
    repair(xx);
    const Time t0 = toTime(xx.validTime());
    if (params_.subgrid.value().enabled.value()) buildSubgrid(t0);
    stepper_ = std::make_unique<IceStepper>(work().mesh(), config_,
                                            subgrid_ ? subForcing_ : source_, forcingOptions_);
    stepper_->initialize(work(), t0);
    if (displacementEnabled()) {
      displacer_ = std::make_unique<UpwindTL>(*mesh_, config_.dims, stepper_->columns().tracers(),
                                              config_.transport,
                                              IcepackColumns::constant("puny"));
    }
    initialized_ = true;
    firstStep_ = true;
    oops::Log::info() << "IceModel initial budget: " << stepper_->budget(work()).str()
                      << std::endl;
  }
}

// -------------------------------------------------------------------------------------------------
void IceModel::repair(ijedi::State & xx) const {
  const RepairParameters & rp = params_.repair.value();
  if (!rp.enabled.value()) return;
  IcepackColumns::initParameters(config_);
  RepairReport r = repairState(*ice_, rp.minArea.value());
  r.allReduce(mesh_->comm());
  oops::Log::info() << "IceModel repair of the State at " << xx.validTime() << ": " << r.str()
                    << " (category values, halos included)" << std::endl;
  mapper_->fromIce(*ice_, xx.fieldSet());
}

// -------------------------------------------------------------------------------------------------
// The repair of a State's fields on a scratch copy of the model's state (the variables outside
// the State from the first initialize, if any): the model's own state is left as it is
RepairReport IceModel::repairFieldSet(atlas::FieldSet & fset) const {
  IceState scratch(*mesh_, config_.dims);
  copyAllFields(ice0_ ? *ice0_ : *ice_, scratch);
  mapper_->toIce(fset, scratch);
  IcepackColumns::initParameters(config_);
  RepairReport r = repairState(scratch, params_.repair.value().minArea.value());
  r.allReduce(mesh_->comm());
  mapper_->fromIce(scratch, fset);
  return r;
}

// -------------------------------------------------------------------------------------------------
// Seeds: cells with ice, and open ocean that may freeze (frzmlt > 0 in the first forcing record,
// or sst within the freezing margin of Tf(sss) unless sst is set to Tf)
void IceModel::buildSubgrid(Time t0) const {
  util::Timer timer(classname(), "buildSubgrid");
  const SubgridParameters & sp = params_.subgrid.value();
  const IceMesh & full = *mesh_;
  std::vector<char> seed(full.nNodes(), 0);
  const auto a = atlas::array::make_view<const double, 2>(ice_->field("aicen"));
  long nIce = 0;
  for (const idx_t n : full.ownedNodes()) {
    for (int k = 0; k < config_.dims.ncat; ++k) seed[n] = seed[n] || a(n, k) > 0.0;
    nIce += seed[n];
  }
  atlas::FieldSet ocean;
  for (const char * name : {"sst", "sss", "frzmlt"}) ocean.add(full.createField(name, 1));
  const std::vector<std::string> present = source_->read(source_->previous(t0), ocean);
  auto has = [&](const char * name) {
    return std::find(present.begin(), present.end(), name) != present.end();
  };
  const bool useSst = has("sst") && has("sss") && !forcingOptions_.sstAtFreezing;
  IcepackColumns::initParameters(config_);
  const auto sst = atlas::array::make_view<const double, 2>(ocean.field("sst"));
  const auto sss = atlas::array::make_view<const double, 2>(ocean.field("sss"));
  const auto frz = atlas::array::make_view<const double, 2>(ocean.field("frzmlt"));
  long nFreeze = 0;
  for (const idx_t n : full.ownedNodes()) {
    if (seed[n] || full.tmask(n) < 0.5) continue;
    const bool freeze =
        (has("frzmlt") && frz(n, 0) > 0.0)
        || (useSst
            && sst(n, 0) - IcepackColumns::freezingTemperature(sss(n, 0)) < sp.freezingMargin.value());
    seed[n] = freeze ? 1 : 0;
    nFreeze += seed[n];
  }
  full.comm().allReduceInPlace(nIce, eckit::mpi::sum());
  full.comm().allReduceInPlace(nFreeze, eckit::mpi::sum());

  subgrid_ = std::make_unique<IceSubgrid>(full, seed, sp.fringe.value());
  iceSub_ = std::make_unique<IceState>(subgrid_->mesh(), config_.dims);
  subgrid_->toSub().execute(ice_->fields(), iceSub_->fields());
  subForcing_ = std::make_shared<SubgridForcing>(source_, full, *subgrid_);
  oops::Log::info() << "IceModel subgrid: " << subgrid_->nActive() << " cells ("
                    << subgrid_->nWet() << " ocean cells on the grid; seeds: " << nIce
                    << " with ice, " << nFreeze << " open ocean that may freeze"
                    << (useSst ? " (sst)" : "") << "; fringe " << sp.fringe.value()
                    << "), " << subgrid_->ownedMin() << " to " << subgrid_->ownedMax()
                    << " cells per task" << std::endl;
}

// -------------------------------------------------------------------------------------------------
void IceModel::step(ijedi::State & xx, const mist::ModelAuxControl &) const {
  util::Timer timer(classname(), "step");
  const bool first = firstStep_;
  firstStep_ = false;
  if (first && displacementEnabled()) {
    // the displacement of the analysis, at the start of the first step (copies to the subgrid)
    displace(xx);
  } else {
    mapper_->toIce(xx.fieldSet(), *ice_);
    if (subgrid_) {
      ScopedTimer st(timers(), "subgrid copies");
      subgrid_->toSub().execute(ice_->fields(), iceSub_->fields(), mapper_->iceFieldNames());
    }
  }
  stepper_->step(work(), toTime(xx.validTime()), tstep_.toSeconds());
  if (subgrid_) {
    ScopedTimer st(timers(), "subgrid copies");
    subgrid_->toFull().execute(iceSub_->fields(), ice_->fields(), mapper_->iceFieldNames());
  }
  mapper_->fromIce(*ice_, xx.fieldSet());
  xx.updateTime(tstep_);
  oops::Log::info() << "IceModel " << xx.validTime() << ": " << stepper_->budget(work()).str()
                    << std::endl;
  checkSubgrid(xx.validTime().toString());
}

// -------------------------------------------------------------------------------------------------
const std::vector<std::string> & IceModel::displacementVariables() {
  static const std::vector<std::string> names = {"sea_ice_eastward_displacement",
                                                 "sea_ice_northward_displacement"};
  return names;
}

UpwindTL::Displacement IceModel::displace(ijedi::State & xx, bool output) const {
  util::Timer timer(classname(), "displace");
  ASSERT(initialized_ && displacer_ && dmap_);
  const std::vector<std::string> & dn = displacementVariables();
  atlas::FieldSet & fs = xx.fieldSet();
  const bool has = fs.has(dn[0]) && fs.has(dn[1]);
  mapper_->toIce(fs, *ice_);
  atlas::Field du = mesh_->createField("du", 1), dv = mesh_->createField("dv", 1);
  if (has) {
    dmap_->toU(fs.field(dn[0]), fs.field(dn[1]), du, dv);
  } else {
    atlas::array::make_view<double, 2>(du).assign(0.0);
    atlas::array::make_view<double, 2>(dv).assign(0.0);
  }
  double dmax = 0.0;
  {
    const auto u = atlas::array::make_view<const double, 2>(du);
    const auto v = atlas::array::make_view<const double, 2>(dv);
    for (const idx_t n : mesh_->ownedNodes()) dmax = std::max(dmax, std::hypot(u(n, 0), v(n, 0)));
    mesh_->comm().allReduceInPlace(dmax, eckit::mpi::max());
  }
  UpwindTL::Displacement tr = displacer_->linearizeDisplacement(*ice_, du, dv);
  ice_->haloExchange();
  const int cells = static_cast<int>(std::ceil(tr.nsub * config_.transport.maxCourant));
  oops::Log::info() << "IceModel displacement at " << xx.validTime() << ": largest "
                    << dmax / 1000.0 << " km, " << tr.nsub << " substeps (up to about " << cells
                    << " cells)" << std::endl;
  if (subgrid_) {
    const int fringe = params_.subgrid.value().fringe.value();
    if (cells > fringe - IceSubgrid::kEdgeReach) {
      oops::Log::warning() << "IceModel displacement: up to " << cells << " cells, more than the"
                           << " subgrid fringe (" << fringe << ") less "
                           << IceSubgrid::kEdgeReach << " cells: widen the fringe" << std::endl;
    }
    ScopedTimer st(timers(), "subgrid copies");
    subgrid_->toSub().execute(ice_->fields(), iceSub_->fields());
  }
  // a converging displacement piles area above 1, which the thermodynamics of the first step
  // would refuse: ridging closes it, as after the transport of a model step (the linear model
  // leaves it out)
  stepper_->closePack(work());
  if (subgrid_) {
    ScopedTimer st(timers(), "subgrid copies");
    subgrid_->toFull().execute(iceSub_->fields(), ice_->fields());
  }
  // the columns from the displaced state
  stepper_->initialize(work(), toTime(xx.validTime()));
  oops::Log::info() << "IceModel displaced state: " << stepper_->budget(work()).str() << std::endl;
  mapper_->fromIce(*ice_, fs);
  if (has) {
    for (const auto & name : dn) atlas::array::make_view<double, 2>(fs.field(name)).assign(0.0);
  }
  const DisplacementParameters & dp = params_.displacement.value();
  if (output && dp.output.value() != boost::none) {
    std::vector<std::string> vars;
    if (params_.restartVariables.value() != boost::none) vars = *params_.restartVariables.value();
    const eckit::LocalConfiguration & io = *dp.output.value();
    // the State fields (the cice io's layout), then the model's variables outside the State
    CiceRestartWriter writer(geom_, io.getString("datapath") + "/" + io.getString("restart_file"));
    for (const std::string & name : mapper_->variableNames()) {
      if (fs.has(name)) writer.add(fs.field(name), mapper_->ciceTargets(name));
    }
    writer.write();
    CiceDynRestart(geom_, io, vars).write(*ice_);
    oops::Log::info() << "IceModel displacement: displaced state written" << std::endl;
  }
  return tr;
}

// -------------------------------------------------------------------------------------------------
void IceModel::restartWork(Time t0) const {
  ASSERT(initialized_);
  stepper_->initialize(work(), t0);
}

void IceModel::stepWork(Time t, IceStepper::Part part) const {
  ASSERT(initialized_);
  stepper_->step(work(), t, tstep_.toSeconds(), part);
  checkSubgrid(toIso(t + static_cast<Time>(tstep_.toSeconds())));
}

void IceModel::checkSubgrid(const std::string & when) const {
  if (!subgrid_) return;
  // ice near the subgrid's edge, which acts as a coast: the result no longer matches the full
  // grid's
  const IceSubgrid & sg = *subgrid_;
  const auto a = atlas::array::make_view<const double, 2>(iceSub_->field("aicen"));
  long edge = 0;
  for (const idx_t n : sg.mesh().ownedNodes()) {
    if (!sg.edgeZone()[n]) continue;
    bool ice = false;
    for (int k = 0; k < config_.dims.ncat; ++k) ice = ice || a(n, k) > 0.0;
    edge += ice ? 1 : 0;
  }
  sg.mesh().comm().allReduceInPlace(edge, eckit::mpi::sum());
  if (edge > 0) {
    oops::Log::warning() << "IceModel subgrid: ice in " << edge << " cells within "
                         << IceSubgrid::kEdgeReach << " cells of the subgrid's edge at " << when
                         << " (the edge acts as a coast there: widen the fringe or rebuild the "
                         << "subgrid)" << std::endl;
  }
  const SubgridForcing::Outside o = subForcing_->takeOutside();
  if (o.cells > 0) {
    oops::Log::warning() << "IceModel subgrid: frzmlt > 0 outside the subgrid in " << o.cells
                         << " cell-records (largest " << o.maxFrzmlt << " W/m2) up to " << when
                         << ": no new ice forms there" << std::endl;
  }
}

void IceModel::finalize(ijedi::State & xx) const {
  if (params_.outputRestart.value() != boost::none) {
    const eckit::LocalConfiguration & io = *params_.outputRestart.value();
    if (!io.has("date") || util::DateTime(io.getString("date")) == xx.validTime()) {
      std::string templ = io.getString("template", "");
      if (templ.empty()) {
        ASSERT_MSG(params_.restart.value() != boost::none,
                   "IceModel output restart: no template and no restart");
        const eckit::LocalConfiguration & r = *params_.restart.value();
        templ = r.getString("datapath", ".") + "/" + r.getString("restart_file");
      }
      writeFullRestart(xx, io, templ, !outputStaged_);
      outputStaged_ = true;
      oops::Log::info() << "IceModel restart at " << xx.validTime() << " written to "
                        << io.getString("datapath", ".") << "/" << io.getString("restart_file")
                        << std::endl;
    }
  }
  // wall time of the phases of the model steps (nested phases are included in their parent)
  oops::Log::info() << "IceModel timing (" << mesh_->comm().size() << " tasks):\n"
                    << timers().report(mesh_->comm()) << std::endl;
}

void IceModel::writeRestart(const eckit::LocalConfiguration & io) const {
  std::vector<std::string> vars;
  if (params_.restartVariables.value() != boost::none) vars = *params_.restartVariables.value();
  if (subgrid_) subgrid_->toFull().execute(iceSub_->fields(), ice_->fields());
  CiceDynRestart(geom_, io, vars).write(*ice_);
}

void IceModel::writeFullRestart(const ijedi::State & xx, const eckit::LocalConfiguration & io,
                                const std::string & templ, bool copyTemplate) const {
  const std::string dir = io.getString("datapath", ".");
  const std::string path = dir + "/" + io.getString("restart_file");
  const eckit::mpi::Comm & comm = mesh_->comm();
  if (copyTemplate && comm.rank() == 0) {
    std::filesystem::create_directories(dir);
    std::filesystem::copy_file(templ, path, std::filesystem::copy_options::overwrite_existing);
  }
  comm.barrier();  // the restart is staged before every task updates it
  // the State fields (IoCICE::write fails in this i-JEDI build: own block writer), then the
  // model's variables outside the State
  CiceRestartWriter writer(geom_, path);
  for (const std::string & name : mapper_->variableNames()) {
    if (xx.fieldSet().has(name)) writer.add(xx.fieldSet().field(name), mapper_->ciceTargets(name));
  }
  writer.write();
  writeRestart(io);
}

Budget IceModel::budget() const { return stepper_->budget(work()); }

void IceModel::print(std::ostream & os) const {
  const char * rh[] = {"none", "free drift", "mevp"};
  os << classname() << ": tstep " << tstep_ << ", Icepack dt " << config_.dt << " s, "
     << config_.dims.ncat << " categories, " << config_.dims.nilyr << " ice layers, "
     << config_.dims.nslyr << " snow layers, rheology "
     << rh[static_cast<int>(config_.dynamics.rheology)] << ", transport "
     << config_.transport.scheme << ", grid_ice " << config_.gridIce;
  if (params_.subgrid.value().enabled.value()) {
    os << ", ice subgrid (fringe " << params_.subgrid.value().fringe.value() << ")";
  }
}

}  // namespace icemodel
