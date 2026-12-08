#include "column/IcepackColumns.h"

#include <cstdio>
#include <sstream>
#include <stdexcept>

#include "atlas/array.h"
#include "eckit/mpi/Comm.h"

extern "C" {
int icb_set_param(const char * key, const char * value);
int icb_init();
void icb_allocate(int n, const double * lat, const double * lon, const double * wet);
void * icb_array(const char * name, int * rank, int * shape);
int icb_query_int(const char * name);
double icb_query_real(const char * name);
void icb_tracer_meta(int * depend, int * nstrata, int * strata, double * base);
double icb_freezing_temperature(double sss);
double icb_mushy_temperature(double q, double s);
double icb_mushy_enthalpy(double t, double s);
void icb_category_bounds(double * h);
int icb_failed_column();
int icb_aggregate();
int icb_init_columns();
int icb_init_shortwave(double dt, double yday, double sec, int restart);
void icb_reset_fluxes();
int icb_step_thermo(double dt, double yday);
int icb_strength();
int icb_step_ridge(double dt, int ndtd);
int icb_step_radiation(double dt, double yday, double sec);
void icb_write_parameters(const char * path);
void icb_set_skip_empty(int flag);
}

namespace icemodel {

bool IcepackColumns::initialised_ = false;
const IcepackColumns * IcepackColumns::active_ = nullptr;

namespace {
// ice_in groups whose keys are column-physics parameters
const char * kGroups[] = {"setup_nml", "grid_nml", "tracer_nml", "thermo_nml", "dynamics_nml",
                          "shortwave_nml", "ponds_nml", "snow_nml", "forcing_nml"};
}  // namespace

// -------------------------------------------------------------------------------------------------
void IcepackColumns::initParameters(const IceConfig & config) {
  const IceDims & dims_ = config.dims;
  if (!initialised_) {
    const Namelist & nml = config.namelist;
    // Physics options this model cannot reproduce: refuse them rather than run something else
    std::vector<std::string> unsupported;
    for (const std::string key : {"tr_aero", "tr_fsd", "tr_iso", "tr_pond_topo",
                                  "tr_pond_sealvl", "tr_fy", "tr_snow", "skl_bgc",
                                  "z_tracers", "formdrag"}) {
      if (nml.has(key) && nml.getBool(key, false)) unsupported.push_back(key + " = .true.");
    }
    if (nml.getString("snwredist", "none") != "none") unsupported.push_back("snwredist");
    if (!unsupported.empty()) {
      std::string msg = "IcepackColumns: ice_in options not supported:";
      for (const auto & u : unsupported) msg += " " + u;
      throw std::runtime_error(msg);
    }
    for (const char * g : kGroups) {
      for (const auto & kv : nml.group(g)) icb_set_param(kv.first.c_str(), kv.second.c_str());
    }
    icb_set_param("ncat", std::to_string(dims_.ncat).c_str());
    icb_set_param("nilyr", std::to_string(dims_.nilyr).c_str());
    icb_set_param("nslyr", std::to_string(dims_.nslyr).c_str());
    if (icb_init() != 0) throw std::runtime_error("Icepack aborted in icb_init");
    initialised_ = true;
  }
}

IcepackColumns::IcepackColumns(const IceMesh & mesh, const IceConfig & config)
    : mesh_(mesh), dims_(config.dims) {
  initParameters(config);
  if (icb_query_int("ncat") != dims_.ncat || icb_query_int("nilyr") != dims_.nilyr
      || icb_query_int("nslyr") != dims_.nslyr) {
    throw std::runtime_error("IcepackColumns: dimensions differ from the first instance");
  }

  skipEmpty_ = config.skipEmptyColumns;

  // columns: the owned nodes
  const auto & owned = mesh_.ownedNodes();
  ncol_ = static_cast<int>(owned.size());
  lat_.resize(ncol_);
  lon_.resize(ncol_);
  wet_.resize(ncol_);
  for (int c = 0; c < ncol_; ++c) {
    lat_[c] = mesh_.lat(owned[c]);
    lon_[c] = mesh_.lon(owned[c]);
    wet_[c] = mesh_.tmask(owned[c]);
  }
  activate();

  // tracer table
  ntrcr_ = icb_query_int("ntrcr");
  std::vector<int> depend(ntrcr_), nstrata(ntrcr_), strata(2 * ntrcr_);
  std::vector<double> base(3 * ntrcr_);
  icb_tracer_meta(depend.data(), nstrata.data(), strata.data(), base.data());
  auto add = [&](int nt, const std::string & field, int nlayers) {
    if (nt <= 0) return;
    for (int k = 0; k < nlayers; ++k) {
      TracerInfo t;
      t.index = nt + k;
      t.field = field;
      t.layer = k;
      t.nlayers = nlayers;
      const int it = t.index - 1;
      t.base = base[it + 0 * ntrcr_] > 0.0 ? 0 : (base[it + 1 * ntrcr_] > 0.0 ? 1 : 2);
      for (int s = 0; s < nstrata[it]; ++s) t.strata.push_back(strata[it + s * ntrcr_]);
      tracers_.push_back(t);
    }
  };
  add(icb_query_int("nt_Tsfc"), "Tsfcn", 1);
  add(icb_query_int("nt_qice"), "qice", dims_.nilyr);
  add(icb_query_int("nt_qsno"), "qsno", dims_.nslyr);
  add(icb_query_int("nt_sice"), "sice", dims_.nilyr);
  add(icb_query_int("nt_iage"), "iage", 1);
  add(icb_query_int("nt_alvl"), "alvl", 1);
  add(icb_query_int("nt_vlvl"), "vlvl", 1);
  add(icb_query_int("nt_apnd"), "apnd", 1);
  add(icb_query_int("nt_hpnd"), "hpnd", 1);
  add(icb_query_int("nt_ipnd"), "ipnd", 1);
  if (static_cast<int>(tracers_.size()) != ntrcr_) {
    throw std::runtime_error("IcepackColumns: " + std::to_string(ntrcr_)
                             + " Icepack tracers, " + std::to_string(tracers_.size())
                             + " mapped to the state");
  }
}

IcepackColumns::~IcepackColumns() {
  if (active_ == this) active_ = nullptr;
}

void IcepackColumns::activate() {
  icb_set_skip_empty(skipEmpty_ ? 1 : 0);
  icb_allocate(ncol_, lat_.data(), lon_.data(), wet_.data());
  active_ = this;
}

// -------------------------------------------------------------------------------------------------
double IcepackColumns::constant(const std::string & name) { return icb_query_real(name.c_str()); }
int IcepackColumns::setting(const std::string & name) { return icb_query_int(name.c_str()); }
double IcepackColumns::freezingTemperature(double sss) { return icb_freezing_temperature(sss); }
double IcepackColumns::mushyTemperature(double q, double s) { return icb_mushy_temperature(q, s); }
double IcepackColumns::mushyEnthalpy(double t, double s) { return icb_mushy_enthalpy(t, s); }
std::vector<double> IcepackColumns::categoryBounds() {
  if (!initialised_) throw std::runtime_error("IcepackColumns::categoryBounds before initParameters");
  std::vector<double> h(icb_query_int("ncat") + 1);
  icb_category_bounds(h.data());
  return h;
}
void IcepackColumns::writeParameters(const std::string & path) {
  icb_write_parameters(path.c_str());
}

double * IcepackColumns::array(const std::string & name, int & rank, int shape[3]) const {
  void * p = icb_array(name.c_str(), &rank, shape);
  if (p == nullptr) throw std::runtime_error("IcepackColumns: no column array " + name);
  return static_cast<double *>(p);
}

void IcepackColumns::check(int ierr, const std::string & where) const {
  // collective: every task learns that one failed and throws
  int failed = ierr != 0 ? 1 : 0;
  mesh_.comm().allReduceInPlace(failed, eckit::mpi::max());
  if (failed == 0) return;
  std::ostringstream msg;
  msg << "Icepack aborted in " << where;
  const int c = icb_failed_column();
  if (ierr != 0 && c > 0 && c <= ncol_) {
    const idx_t n = mesh_.ownedNodes()[c - 1];
    msg << " at node " << n << " (i, j) = (" << mesh_.iIndex(n) << ", " << mesh_.jIndex(n)
        << "), lon " << mesh_.lon(n) << ", lat " << mesh_.lat(n);
  } else if (ierr == 0) {
    msg << " on another task";
  }
  throw IcepackAbort(msg.str());
}

// -------------------------------------------------------------------------------------------------
void IcepackColumns::stateToColumns(const IceState & state) {
  int rank, shape[3];
  double * aicen = array("aicen", rank, shape);
  double * vicen = array("vicen", rank, shape);
  double * vsnon = array("vsnon", rank, shape);
  double * trcrn = array("trcrn", rank, shape);
  const int ncat = dims_.ncat;
  const auto & owned = mesh_.ownedNodes();
  const auto a = atlas::array::make_view<const double, 2>(state.field("aicen"));
  const auto v = atlas::array::make_view<const double, 2>(state.field("vicen"));
  const auto s = atlas::array::make_view<const double, 2>(state.field("vsnon"));
  std::vector<atlas::array::ArrayView<const double, 2>> tv;
  for (const auto & t : tracers_) {
    tv.push_back(atlas::array::make_view<const double, 2>(state.field(t.field)));
  }
  for (int c = 0; c < ncol_; ++c) {
    const idx_t n = owned[c];
    for (int k = 0; k < ncat; ++k) {
      aicen[c * ncat + k] = a(n, k);
      vicen[c * ncat + k] = v(n, k);
      vsnon[c * ncat + k] = s(n, k);
      for (size_t t = 0; t < tracers_.size(); ++t) {
        const auto & ti = tracers_[t];
        trcrn[(static_cast<size_t>(c) * ncat + k) * ntrcr_ + ti.index - 1] =
            tv[t](n, k * ti.nlayers + ti.layer);
      }
    }
  }
  check(icb_aggregate(), "aggregate");
}

void IcepackColumns::columnsToState(IceState & state) const {
  int rank, shape[3];
  const double * aicen = array("aicen", rank, shape);
  const double * vicen = array("vicen", rank, shape);
  const double * vsnon = array("vsnon", rank, shape);
  const double * trcrn = array("trcrn", rank, shape);
  const int ncat = dims_.ncat;
  const auto & owned = mesh_.ownedNodes();
  auto a = atlas::array::make_view<double, 2>(state.field("aicen"));
  auto v = atlas::array::make_view<double, 2>(state.field("vicen"));
  auto s = atlas::array::make_view<double, 2>(state.field("vsnon"));
  std::vector<atlas::array::ArrayView<double, 2>> tv;
  for (const auto & t : tracers_) tv.push_back(atlas::array::make_view<double, 2>(state.field(t.field)));
  for (int c = 0; c < ncol_; ++c) {
    const idx_t n = owned[c];
    if (mesh_.tmask(n) < 0.5) continue;
    for (int k = 0; k < ncat; ++k) {
      a(n, k) = aicen[c * ncat + k];
      v(n, k) = vicen[c * ncat + k];
      s(n, k) = vsnon[c * ncat + k];
      for (size_t t = 0; t < tracers_.size(); ++t) {
        const auto & ti = tracers_[t];
        tv[t](n, k * ti.nlayers + ti.layer) =
            trcrn[(static_cast<size_t>(c) * ncat + k) * ntrcr_ + ti.index - 1];
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------
void IcepackColumns::restartExtrasToColumns(const IceState & state) {
  for (const std::string name : {"scale_factor", "coszen", "swvdr", "swvdf", "swidr", "swidf",
                                 "strocnxT", "strocnyT", "fsnow"}) {
    nodeToColumns(state.field(name), name);
  }
  int rank, shape[3];
  const auto & owned = mesh_.ownedNodes();
  for (const auto & pair : {std::make_pair(std::string("dhs"), std::string("dhsn")),
                            std::make_pair(std::string("ffrac"), std::string("ffracn"))}) {
    double * p = array(pair.second, rank, shape);
    const auto v = atlas::array::make_view<const double, 2>(state.field(pair.first));
    for (int c = 0; c < ncol_; ++c) {
      for (int k = 0; k < dims_.ncat; ++k) p[c * dims_.ncat + k] = v(owned[c], k);
    }
  }
}

void IcepackColumns::restartExtrasToState(IceState & state) const {
  for (const std::string name : {"scale_factor", "coszen", "swvdr", "swvdf", "swidr", "swidf",
                                 "strocnxT", "strocnyT", "fsnow"}) {
    columnsToNode(name, state.field(name));
  }
  int rank, shape[3];
  const auto & owned = mesh_.ownedNodes();
  for (const auto & pair : {std::make_pair(std::string("dhs"), std::string("dhsn")),
                            std::make_pair(std::string("ffrac"), std::string("ffracn"))}) {
    const double * p = array(pair.second, rank, shape);
    auto v = atlas::array::make_view<double, 2>(state.field(pair.first));
    for (int c = 0; c < ncol_; ++c) {
      if (mesh_.tmask(owned[c]) < 0.5) continue;
      for (int k = 0; k < dims_.ncat; ++k) v(owned[c], k) = p[c * dims_.ncat + k];
    }
  }
}

// -------------------------------------------------------------------------------------------------
void IcepackColumns::nodeToColumns(const atlas::Field & f, const std::string & name) {
  int rank, shape[3];
  double * p = array(name, rank, shape);
  const auto v = atlas::array::make_view<const double, 2>(f);
  const auto & owned = mesh_.ownedNodes();
  for (int c = 0; c < ncol_; ++c) p[c] = v(owned[c], 0);
}

void IcepackColumns::columnsToNode(const std::string & name, atlas::Field & f) const {
  int rank, shape[3];
  const double * p = array(name, rank, shape);
  auto v = atlas::array::make_view<double, 2>(f);
  const auto & owned = mesh_.ownedNodes();
  for (int c = 0; c < ncol_; ++c) v(owned[c], 0) = p[c];
}

void IcepackColumns::forcingToColumns(const atlas::FieldSet & forcing) {
  for (const std::string name : {"zlvl", "uatm", "vatm", "wind", "potT", "Tair", "Qa", "rhoa",
                                 "frain", "fsnow", "flw", "swvdr", "swvdf", "swidr", "swidf",
                                 "sst", "sss", "frzmlt"}) {
    nodeToColumns(forcing.field(name), name);
  }
  // freezing temperature of the forcing's salinity
  int rank, shape[3];
  const double * sss = array("sss", rank, shape);
  double * Tf = array("Tf", rank, shape);
  for (int c = 0; c < ncol_; ++c) Tf[c] = icb_freezing_temperature(sss[c]);
}

// -------------------------------------------------------------------------------------------------
void IcepackColumns::resetFluxes() { icb_reset_fluxes(); }

void IcepackColumns::initShortwave(double dt, Time tEnd, bool restart) {
  check(icb_init_shortwave(dt, dayOfYear(tEnd), secondsOfDay(tEnd), restart ? 1 : 0),
        "init_shortwave");
}

void IcepackColumns::stepThermo(double dt, Time tEnd) {
  check(icb_step_thermo(dt, dayOfYear(tEnd)), "thermodynamics");
}

void IcepackColumns::strength() { check(icb_strength(), "ice_strength"); }

void IcepackColumns::stepRidge(double dt) { check(icb_step_ridge(dt, 1), "ridging"); }

void IcepackColumns::stepRadiation(double dt, Time tEnd) {
  check(icb_step_radiation(dt, dayOfYear(tEnd), secondsOfDay(tEnd)), "radiation");
}

}  // namespace icemodel
