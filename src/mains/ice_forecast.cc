// ice_forecast.x config.yaml
//
// Builds the i-JEDI MOM6 geometry, reads the initial state from a CICE restart (i-JEDI State
// through the cice io, plus the model's own variables), steps the sea-ice model to the forecast
// length and writes CICE restarts at the output times. An output restart is a copy of the
// template restart (the initial condition's by default), updated in place.

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "atlas/functionspace/NodeColumns.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "mist/base/ModelAuxControl.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Application.h"
#include "oops/runs/Run.h"
#include "oops/util/DateTime.h"
#include "oops/util/Duration.h"
#include "oops/util/Logger.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"
#include "ijedi/State/State.h"

#include "util/Calendar.h"
#include "grid/IceMesh.h"
#include "CiceRestartWriter.h"
#include "IceMeshFromGeometry.h"
#include "IceModel.h"
#include "StateMapper.h"

namespace icemodel {

class IceForecast : public oops::Application {
 public:
  explicit IceForecast(const eckit::mpi::Comm & comm = oops::mpi::world()) : Application(comm) {}

  int execute(const eckit::Configuration & conf) const override {
    const eckit::mpi::Comm & comm = getComm();
    const ijedi::Geometry geom(conf.getSubConfiguration("geometry"), comm);

    eckit::LocalConfiguration ic = conf.getSubConfiguration("initial condition");
    const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom);
    const StateMapper mapper(IceDims{mom6.nSeaIceCategories(), mom6.nSeaIceLayers(),
                                     mom6.nSnowLayers()});
    if (!ic.has("state variables")) ic.set("state variables", mapper.variableNames());
    ijedi::State xx(geom, ic);
    oops::Log::info() << "Initial state: " << xx.validTime() << std::endl;

    eckit::LocalConfiguration mconf = conf.getSubConfiguration("model");
    const eckit::LocalConfiguration icIo = ic.getSubConfiguration("io");
    if (!mconf.has("restart")) {
      eckit::LocalConfiguration r;
      r.set("datapath", icIo.getString("datapath", "."));
      r.set("restart_file", icIo.getString("restart_file"));
      mconf.set("restart", r);
    }
    IceModel model(geom, mconf);

    if (conf.getBool("check mesh", false)) {
      // every task reports; a missing stencil point is an error
      const IceMesh::QuadReport q = model.mesh().checkQuads();
      const IceMesh::StencilReport st = model.mesh().checkStencils();
      std::ostringstream os;
      os << "Mesh check task " << comm.rank() << ": " << q.nQuads << " quads (" << q.nFoldQuads
         << " fold), " << q.nHaloQuads << " halo quads (" << q.nHaloFoldQuads << " fold), "
         << q.nQuadSWMismatch << " quads off the (i, j) layout; " << st.nOwnedWet
         << " owned wet nodes (" << st.foldNodes << " on the fold row, " << st.foldNeighbours
         << " neighbours across the fold), missing: " << st.missingNeighbours
         << " neighbours, " << st.missingCorners << " corner U points, " << st.missingUCells
         << " U-point cells" << st.firstMissing;
      for (size_t r = 0; r < comm.size(); ++r) {
        if (r == comm.rank()) std::cout << os.str() << std::endl;
        comm.barrier();
      }
      size_t missing = st.missingNeighbours + st.missingCorners + st.missingUCells
                       + q.nQuadSWMismatch;
      comm.allReduceInPlace(missing, eckit::mpi::sum());
      if (missing > 0) throw eckit::UserError("mesh check failed: incomplete stencils", Here());
    }

    model.initialize(xx);

    // decomposition (for figures): one file per task and grid, the global indices of its owned
    // cells, <prefix>.<full|subgrid>.<task>.txt
    if (conf.has("decomposition files")) {
      const std::string prefix = conf.getString("decomposition files");
      auto dump = [&](const IceMesh & m, const std::string & name) {
        std::ofstream f(prefix + "." + name + "." + std::to_string(comm.rank()) + ".txt");
        for (const idx_t n : m.ownedNodes()) f << m.globalIndex(n) << "\n";
      };
      dump(model.mesh(), "full");
      if (model.subgrid() != nullptr) dump(model.subgrid()->mesh(), "subgrid");
    }
    const mist::ModelAuxControl aux(geom, eckit::LocalConfiguration());
    const Budget initialBudget = model.budget();

    // output times
    const util::DateTime t0 = xx.validTime();
    const util::Duration length(conf.getString("forecast length", "PT0S"));
    const util::DateTime tEnd = t0 + length;
    const eckit::LocalConfiguration out = conf.getSubConfiguration("output");
    const util::Duration freq(out.getString("frequency", length.toString()));
    // first output after the start (default: one frequency), e.g. to align with a model that
    // writes on the clock (standalone CICE's dumpfreq = 'h' writes at multiples of n hours)
    const util::Duration first(out.getString("first", freq.toString()));
    const bool writeInitial = out.getBool("write initial", length.toSeconds() == 0);
    const std::string templ = out.getString(
        "template", icIo.getString("datapath", ".") + "/" + icIo.getString("restart_file"));

    auto write = [&](const util::DateTime & t) {
      eckit::LocalConfiguration io = out.getSubConfiguration("io");
      const Time tt = parseIso(t.toString());
      const std::string file = formatTime(io.getString("restart_file"), tt);
      const std::string path = io.getString("datapath", ".") + "/" + file;
      if (comm.rank() == 0) {
        std::filesystem::create_directories(io.getString("datapath", "."));
        std::filesystem::copy_file(templ, path,
                                   std::filesystem::copy_options::overwrite_existing);
      }
      comm.barrier();  // the restart is staged before every task updates it
      io.set("restart_file", file);
      // the State fields (IoCICE::write fails in this i-JEDI build: own block writer)
      CiceRestartWriter writer(geom, path);
      for (const auto & f : xx.fieldSet()) writer.add(f, mapper.ciceTargets(f.name()));
      writer.write();
      model.writeRestart(io);
      oops::Log::info() << "Wrote " << path << " at " << t << std::endl;
    };

    if (writeInitial) write(t0);
    util::DateTime t = t0;
    util::DateTime nextOut = t0 + first;
    while (t < tEnd) {
      model.step(xx, aux);
      t = xx.validTime();
      if (t >= nextOut || t == tEnd) {
        write(t);
        nextOut = t + freq;
      }
    }
    model.finalize(xx);

    const Budget b = model.budget();
    // budgets for the tests: initial and final, JSON, from task 0
    if (conf.has("budget file") && comm.rank() == 0) {
      std::ofstream bf(conf.getString("budget file"));
      bf << std::setprecision(17) << "{";
      auto put = [&bf](const char * name, const Budget & x, bool last) {
        bf << "\"" << name << "\": {\"area\": " << x.area << ", \"ice_volume\": " << x.iceVolume
           << ", \"snow_volume\": " << x.snowVolume << ", \"salt\": " << x.salt
           << ", \"enthalpy\": " << x.enthalpy << ", \"min_aicen\": " << x.minAicen
           << ", \"min_vicen\": " << x.minVicen << ", \"min_vsnon\": " << x.minVsnon
           << ", \"max_aice\": " << x.maxAice << ", \"max_speed\": " << x.maxSpeed << "}"
           << (last ? "" : ", ");
      };
      put("initial", initialBudget, false);
      put("final", b, true);
      bf << "}" << std::endl;
    }
    oops::Log::test() << std::setprecision(14) << "Final budget: area " << b.area
                      << " ice volume " << b.iceVolume << " snow volume " << b.snowVolume
                      << " salt " << b.salt << " enthalpy " << b.enthalpy << std::endl;
    return 0;
  }

 private:
  std::string appname() const override { return "icemodel::IceForecast"; }
};

}  // namespace icemodel

int main(int argc, char ** argv) {
  oops::Run run(argc, argv);
  icemodel::IceForecast app;
  return run.execute(app);
}
