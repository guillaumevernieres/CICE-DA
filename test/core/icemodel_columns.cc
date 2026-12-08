// icemodel_columns.x: the model's column physics (no dynamics, no transport) on a vector of
// columns, with the restart format and the constant forcing of the Icepack reference driver
// (icedrv), for the M1 comparison with icedrv.
//
// Usage: icemodel_columns.x <ice_in> <restart_in.nc> <restart_out.nc> <nsteps> <dt>
//                           <start ISO date> <season: winter|summer> [parameters_out.txt]
//
// Columns are at icedrv's positions (TLAT = 90 - 0.5 (i - 1) degrees, TLON = 0); column 4 is
// land, as in icedrv. The forcing is icedrv's default forcing of the season (init_coupler_flux)
// with prescribed ocean (oceanmixed_ice = .false.).
#include <netcdf.h>

#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "atlas/library.h"
#include "atlas/mesh.h"
#include "atlas/mesh/MeshBuilder.h"
#include "eckit/mpi/Comm.h"

#include "util/Calendar.h"
#include "forcing/Forcing.h"
#include "IceConfig.h"
#include "grid/IceMesh.h"
#include "state/IceState.h"
#include "IceStepper.h"
#include "column/IcepackColumns.h"
#include "util/Namelist.h"

using namespace icemodel;

namespace {
void nc(int status, const std::string & what) {
  if (status != NC_NOERR) throw std::runtime_error(what + ": " + nc_strerror(status));
}

// (ncat, ni) or (ni) variable of an icedrv restart <-> node field (levels = ncat or 1)
void readVar(int ncid, const std::string & name, atlas::Field & f, int level0 = 0,
             int stride = 1) {
  int varid;
  nc(nc_inq_varid(ncid, name.c_str(), &varid), name);
  int ndims;
  nc(nc_inq_varndims(ncid, varid, &ndims), name);
  auto v = atlas::array::make_view<double, 2>(f);
  const int ni = v.shape(0);
  const int ncat = ndims == 2 ? (f.shape(1) - level0 + stride - 1) / stride : 1;
  std::vector<double> buf(static_cast<size_t>(ni) * ncat);
  nc(nc_get_var_double(ncid, varid, buf.data()), name);
  for (int k = 0; k < ncat; ++k) {
    for (int i = 0; i < ni; ++i) v(i, level0 + k * stride) = buf[static_cast<size_t>(k) * ni + i];
  }
}

void writeVar(int ncid, int dimCat, int dimI, const std::string & name, const atlas::Field & f,
              int ncat, int level0 = 0, int stride = 1) {
  const auto v = atlas::array::make_view<const double, 2>(f);
  const int ni = v.shape(0);
  int varid;
  if (ncat > 0) {
    const int dims[2] = {dimCat, dimI};
    nc(nc_def_var(ncid, name.c_str(), NC_DOUBLE, 2, dims, &varid), name);
  } else {
    nc(nc_def_var(ncid, name.c_str(), NC_DOUBLE, 1, &dimI, &varid), name);
  }
  nc(nc_enddef(ncid), name);
  const int nk = ncat > 0 ? ncat : 1;
  std::vector<double> buf(static_cast<size_t>(ni) * nk);
  for (int k = 0; k < nk; ++k) {
    for (int i = 0; i < ni; ++i) buf[static_cast<size_t>(k) * ni + i] = v(i, level0 + k * stride);
  }
  nc(nc_put_var_double(ncid, varid, buf.data()), name);
  nc(nc_redef(ncid), name);
}
}  // namespace

int main(int argc, char ** argv) {
  if (argc < 8) {
    std::cerr << "usage: " << argv[0]
              << " ice_in restart_in.nc restart_out.nc nsteps dt start season [params.txt]"
              << std::endl;
    return 2;
  }
  atlas::initialize(argc, argv);
  int status = 0;
  try {
    const std::string iceIn = argv[1], rin = argv[2], rout = argv[3];
    const int nsteps = std::stoi(argv[4]);
    const double dt = std::stod(argv[5]);
    const Time t0 = parseIso(argv[6]);
    const std::string season = argv[7];

    IceConfig config;
    config.namelist = Namelist(iceIn);
    config.dims.ncat = config.namelist.getInt("ncat", 5);
    config.dims.nilyr = config.namelist.getInt("nilyr", 7);
    config.dims.nslyr = config.namelist.getInt("nslyr", 1);
    config.dt = dt;
    config.dynamics.rheology = DynamicsConfig::Rheology::none;
    config.transport.scheme = "none";

    // columns
    int ncid;
    nc(nc_open(rin.c_str(), NC_NOWRITE, &ncid), rin);
    int dimid;
    size_t ni;
    nc(nc_inq_dimid(ncid, "ni", &dimid), "ni");
    nc(nc_inq_dimlen(ncid, dimid, &ni), "ni");
    std::vector<double> lon(ni, 0.0), lat(ni);
    std::vector<int> ghost(ni, 0), part(ni, 0);
    std::vector<atlas::gidx_t> gidx(ni);
    std::vector<atlas::idx_t> ridx(ni);
    for (size_t i = 0; i < ni; ++i) {
      lat[i] = 90.0 - 0.5 * static_cast<double>(i);
      gidx[i] = static_cast<atlas::gidx_t>(i + 1);
      ridx[i] = static_cast<atlas::idx_t>(i + 1);
    }
    const atlas::mesh::MeshBuilder builder;
    eckit::LocalConfiguration meshConf;
    meshConf.set("mpi_comm", "world");
    atlas::Mesh mesh = builder(lon, lat, ghost, gidx, ridx, 1, part, {}, {}, {}, {}, meshConf);
    atlas::functionspace::NodeColumns fs(mesh);
    std::vector<double> area(ni, 1.0e8), dx(ni, 1.0e4), wet(ni, 1.0);
    if (ni >= 4) wet[3] = 0.0;  // icedrv's land column
    IceMesh::Grid grid;
    grid.ni = static_cast<int>(ni);
    grid.nj = 1;
    grid.fold = false;
    IceMesh imesh(fs, grid, area, dx, dx, wet);

    // initial state from the icedrv restart
    IceState state(imesh, config.dims);
    const int ncat = config.dims.ncat, nilyr = config.dims.nilyr, nslyr = config.dims.nslyr;
    for (const std::string v : {"aicen", "vicen", "vsnon", "Tsfcn"}) readVar(ncid, v, state.field(v));
    char lll[8];
    for (int k = 0; k < nilyr; ++k) {
      std::snprintf(lll, sizeof(lll), "%03d", k + 1);
      readVar(ncid, std::string("qice") + lll, state.field("qice"), k, nilyr);
      readVar(ncid, std::string("sice") + lll, state.field("sice"), k, nilyr);
    }
    for (int k = 0; k < nslyr; ++k) {
      std::snprintf(lll, sizeof(lll), "%03d", k + 1);
      readVar(ncid, std::string("qsno") + lll, state.field("qsno"), k, nslyr);
    }
    const std::map<std::string, std::string> restartNames = {
        {"iage", "iage"}, {"alvl", "alvl"}, {"vlvl", "vlvl"}, {"apnd", "apnd"},
        {"hpnd", "hpnd"}, {"ipnd", "ipnd"}, {"dhs", "dhsn"}, {"ffrac", "ffracn"},
        {"scale_factor", "scale_factor"}, {"swvdr", "swvdr"}, {"swvdf", "swvdf"},
        {"swidr", "swidr"}, {"swidf", "swidf"}, {"fsnow", "fsnow"}};
    for (const auto & kv : restartNames) readVar(ncid, kv.second, state.field(kv.first));
    nc(nc_close(ncid), rin);

    // icedrv's default forcing (init_coupler_flux) and prescribed ocean
    std::map<std::string, double> f = {{"zlvl", 10.0}, {"rhoa", 1.3}, {"uatm", 5.0},
                                       {"vatm", 5.0}, {"frain", 0.0}, {"sss", 34.0},
                                       {"sst", -1.8}, {"frzmlt", 0.0}, {"uocn", 0.0},
                                       {"vocn", 0.0}};
    const auto sv = atlas::array::make_view<const double, 2>(state.field("swvdr"));
    const auto fsn = atlas::array::make_view<const double, 2>(state.field("fsnow"));
    f["fsnow"] = fsn(0, 0);
    if (season == "winter") {
      f.insert({{"Tair", 253.0}, {"potT", 253.0}, {"Qa", 0.0006}, {"flw", 180.0}});
    } else if (season == "summer") {
      f.insert({{"Tair", 273.0}, {"potT", 273.0}, {"Qa", 0.0035}, {"flw", 280.0}});
    } else {
      throw std::runtime_error("season must be winter or summer");
    }
    // icedrv keeps the restart's shortwave with default forcing
    for (const std::string b : {"swvdr", "swvdf", "swidr", "swidf"}) {
      f[b] = atlas::array::make_view<const double, 2>(state.field(b))(0, 0);
    }
    (void)sv;
    auto source = std::make_shared<ConstantForcing>(f);
    ForcingOptions fo;
    fo.interpolate = false;
    IceStepper stepper(imesh, config, source, fo);
    if (argc > 8) IcepackColumns::writeParameters(argv[8]);

    stepper.initialize(state, t0);
    // icedrv evaluates yday/sec at the end of each step, as the stepper does
    for (int s = 0; s < nsteps; ++s) stepper.substep(state, t0 + static_cast<Time>(s * dt));

    // output in the icedrv restart layout
    nc(nc_create(rout.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid), rout);
    int dimI, dimCat;
    nc(nc_def_dim(ncid, "ni", ni, &dimI), "ni");
    nc(nc_def_dim(ncid, "ncat", ncat, &dimCat), "ncat");
    for (const std::string v : {"aicen", "vicen", "vsnon", "Tsfcn", "iage", "alvl", "vlvl",
                                "apnd", "hpnd", "ipnd"}) {
      writeVar(ncid, dimCat, dimI, v, state.field(v), ncat);
    }
    writeVar(ncid, dimCat, dimI, "dhsn", state.field("dhs"), ncat);
    writeVar(ncid, dimCat, dimI, "ffracn", state.field("ffrac"), ncat);
    for (int k = 0; k < nilyr; ++k) {
      std::snprintf(lll, sizeof(lll), "%03d", k + 1);
      writeVar(ncid, dimCat, dimI, std::string("qice") + lll, state.field("qice"), ncat, k, nilyr);
      writeVar(ncid, dimCat, dimI, std::string("sice") + lll, state.field("sice"), ncat, k, nilyr);
    }
    for (int k = 0; k < nslyr; ++k) {
      std::snprintf(lll, sizeof(lll), "%03d", k + 1);
      writeVar(ncid, dimCat, dimI, std::string("qsno") + lll, state.field("qsno"), ncat, k, nslyr);
    }
    for (const std::string v : {"scale_factor", "swvdr", "swvdf", "swidr", "swidf"}) {
      writeVar(ncid, dimCat, dimI, v, state.field(v), 0);
    }
    nc(nc_close(ncid), rout);
    std::cout << "icemodel_columns: " << nsteps << " steps, budget "
              << stepper.budget(state).str() << std::endl;
  } catch (std::exception & e) {
    std::cerr << "icemodel_columns: " << e.what() << std::endl;
    status = 1;
  }
  atlas::finalize();
  return status;
}
