// Forcing options of the CICE standalone (JRA55) convention, on a 3-node mesh:
//   hold (previous record) against linear interpolation, the rain/snow split of fprecip,
//   the Tair cap over ice, potT = Tair and constant rhoa.
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "atlas/library.h"
#include "atlas/mesh.h"
#include "atlas/mesh/MeshBuilder.h"
#include "eckit/config/LocalConfiguration.h"

#include "forcing/Forcing.h"
#include "grid/IceMesh.h"

namespace {
using namespace icemodel;

int failures = 0;
void check(bool ok, const std::string & what) {
  if (!ok) {
    std::cerr << "FAILED: " << what << std::endl;
    ++failures;
  }
}
bool near(double a, double b) { return std::abs(a - b) <= 1.0e-12 * std::max(1.0, std::abs(b)); }

// Two records, 3 h apart; every field differs between them; Tair per node
class TwoRecords : public ForcingSource {
 public:
  Time previous(Time t) const override { return t < 10800 ? 0 : 10800; }
  Time next(Time t) const override { return t < 10800 ? 10800 : 21600; }
  std::vector<std::string> read(Time t, atlas::FieldSet & out) const override {
    const double r = t == 0 ? 0.0 : 1.0;
    const std::map<std::string, double> v = {
        {"Qa", 0.001 + 0.001 * r}, {"uatm", 4.0 + 4.0 * r}, {"vatm", 0.0}, {"flw", 200.0 + 100.0 * r},
        {"fsw", 100.0 + 100.0 * r}, {"fprecip", 1.0e-5 + 1.0e-5 * r}, {"sst", -1.8},
        {"sss", 34.0}};
    std::vector<std::string> present;
    for (const auto & kv : v) {
      atlas::array::make_view<double, 2>(out.field(kv.first)).assign(kv.second);
      present.push_back(kv.first);
    }
    // node 0: cold; node 1: above freezing (rain); node 2: warm, under ice (capped -> 273.25)
    auto T = atlas::array::make_view<double, 2>(out.field("Tair"));
    T(0, 0) = 250.0 + 10.0 * r;
    T(1, 0) = 275.0;
    T(2, 0) = 280.0;
    present.push_back("Tair");
    return present;
  }
};
}  // namespace

int main(int argc, char ** argv) {
  atlas::initialize(argc, argv);
  {
    const int ni = 3;
    std::vector<double> lon(ni, 0.0), lat = {80.0, 70.0, 60.0};
    std::vector<int> ghost(ni, 0), part(ni, 0);
    std::vector<atlas::gidx_t> gidx = {1, 2, 3};
    std::vector<atlas::idx_t> ridx = {1, 2, 3};
    eckit::LocalConfiguration meshConf;
    meshConf.set("mpi_comm", "world");
    const atlas::mesh::MeshBuilder builder;
    atlas::Mesh mesh = builder(lon, lat, ghost, gidx, ridx, 1, part, {}, {}, {}, {}, meshConf);
    atlas::functionspace::NodeColumns fs(mesh);
    std::vector<double> area(ni, 1.0e8), dx(ni, 1.0e4), wet(ni, 1.0);
    IceMesh::Grid grid;
    grid.ni = ni;
    grid.nj = 1;
    grid.fold = false;
    IceMesh imesh(fs, grid, area, dx, dx, wet);

    ForcingOptions fo;
    fo.convention = "cice standalone";
    fo.hold = {"fsw", "flw", "fprecip"};
    fo.capTairOverIce = true;
    Forcing forcing(imesh, std::make_shared<TwoRecords>(), fo);
    atlas::FieldSet out = forcing.createFields();
    atlas::Field aice = imesh.createField("aice", 1);
    auto a = atlas::array::make_view<double, 2>(aice);
    a(0, 0) = 0.9;
    a(1, 0) = 0.05;  // below the cap threshold
    a(2, 0) = 0.5;

    forcing.evaluate(2700, out, &aice);  // a quarter of the way to the second record
    auto v = [&](const std::string & n, int i) {
      return atlas::array::make_view<const double, 2>(out.field(n))(i, 0);
    };
    check(near(v("Tair", 0), 252.5), "Tair interpolated");
    check(near(v("Qa", 0), 0.00125), "Qa interpolated");
    check(near(v("uatm", 0), 5.0) && near(v("wind", 0), 5.0), "wind interpolated");
    check(near(v("flw", 0), 200.0), "flw held");
    check(near(v("swvdr", 0), 0.28 * 100.0), "fsw held, band fraction");
    check(near(v("fsnow", 0), 1.0e-5) && v("frain", 0) == 0.0, "cold: snow, held");
    check(near(v("frain", 1), 1.0e-5) && v("fsnow", 1) == 0.0, "warm open water: rain");
    check(near(v("Tair", 1), 275.0), "no cap below aice 0.1");
    check(near(v("Tair", 2), 273.25), "Tair capped over ice");
    check(near(v("frain", 2), 1.0e-5), "capped at Tffresh + 0.1: still rain");
    check(near(v("potT", 0), v("Tair", 0)) && near(v("potT", 2), 273.25), "potT = Tair");
    check(near(v("rhoa", 0), 1.3), "rhoa constant");
    check(near(v("zlvl", 0), 10.0), "zlvl default");

    // the default convention interpolates everything
    ForcingOptions nuopc;
    Forcing f2(imesh, std::make_shared<TwoRecords>(), nuopc);
    f2.evaluate(2700, out);
    check(near(v("flw", 0), 225.0), "nuopc: flw interpolated");
    check(near(v("Tair", 2), 280.0), "nuopc: no cap");
    check(!near(v("potT", 0), v("Tair", 0)) || std::abs(nuopc.pbot - 100000.0) < 1.0, "nuopc potT");
  }
  atlas::finalize();
  if (failures == 0) std::cout << "test_forcing: all checks passed" << std::endl;
  return failures == 0 ? 0 : 1;
}
