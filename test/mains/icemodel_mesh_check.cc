// icemodel_mesh_check.x config.yaml: checks the i-JEDI MOM6 geometry's node function space against
// what atlas' NodeColumns gather/scatter assume (diagnostic of the memory corruption of SABER's
// diffusion calibration: util::createRandomFieldSet gathers on this function space).
//
// atlas counts a node as owned (gathered) when its partition is this task and its remote index is
// the node itself; the global field has nb_nodes_global() entries. Reports per task: the nodes,
// the ghost flags, the nodes atlas owns, the owned nodes that are flagged ghost or whose global
// index is not unique among the owned nodes (with their positions), and the gathered and global
// sizes.
#include <algorithm>
#include <map>
#include <vector>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "atlas/mesh/Nodes.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/mpi/Comm.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Application.h"
#include "oops/runs/Run.h"
#include "oops/util/Logger.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"

namespace icemodel {

class MeshCheck : public oops::Application {
 public:
  explicit MeshCheck(const eckit::mpi::Comm & comm = oops::mpi::world()) : Application(comm) {}

  int execute(const eckit::Configuration & conf) const override {
    const eckit::mpi::Comm & comm = getComm();
    const ijedi::Geometry geom(conf.getSubConfiguration("geometry"), comm);
    const atlas::functionspace::NodeColumns fs(geom.functionSpace());
    const atlas::mesh::Nodes & nodes = fs.mesh().nodes();
    const auto part = atlas::array::make_view<int, 1>(nodes.partition());
    const auto ridx = atlas::array::make_indexview<atlas::idx_t, 1>(nodes.remote_index());
    const auto ghost = atlas::array::make_view<int, 1>(nodes.ghost());
    const auto gidx = atlas::array::make_view<atlas::gidx_t, 1>(nodes.global_index());
    const auto lonlat = atlas::array::make_view<double, 2>(nodes.lonlat());
    const int rank = static_cast<int>(comm.rank());

    const auto flags = atlas::array::make_view<int, 1>(nodes.flags());
    long nTopoGhost = 0, nNotOwnedNoTopoGhost = 0, nGhostNoTopo = 0;
    atlas::gidx_t gmax = 0;
    for (atlas::idx_t n = 0; n < fs.size(); ++n) {
      const bool tg = atlas::mesh::Nodes::Topology::check(flags(n),
                                                          atlas::mesh::Nodes::Topology::GHOST);
      nTopoGhost += tg;
      nNotOwnedNoTopoGhost += !tg && !(part(n) == rank && ridx(n) == n);
      nGhostNoTopo += !tg && ghost(n) != 0;
      gmax = std::max(gmax, gidx(n));
    }
    long tg[3] = {nTopoGhost, nNotOwnedNoTopoGhost, nGhostNoTopo};
    for (long & t : tg) comm.allReduceInPlace(t, eckit::mpi::sum());
    comm.allReduceInPlace(gmax, eckit::mpi::max());
    oops::Log::info() << "mesh check: " << tg[0] << " nodes flagged Topology::GHOST, " << tg[1]
                      << " not owned and not flagged GHOST, " << tg[2]
                      << " with ghost = 1 and not flagged GHOST; largest global index " << gmax
                      << std::endl;
    long nOwned = 0, nGhostFlag = 0, nOwnedGhostFlag = 0;
    std::map<atlas::gidx_t, std::vector<atlas::idx_t>> owners;
    for (atlas::idx_t n = 0; n < fs.size(); ++n) {
      nGhostFlag += ghost(n) != 0;
      const bool owned = part(n) == rank && ridx(n) == n;
      if (!owned) continue;
      ++nOwned;
      owners[gidx(n)].push_back(n);
      if (ghost(n) != 0) {
        ++nOwnedGhostFlag;
        oops::Log::info() << "task " << rank << ": node " << n << " gidx " << gidx(n)
                          << " is owned for atlas but flagged ghost, at " << lonlat(n, 0)
                          << ", " << lonlat(n, 1) << std::endl;
      }
    }
    long nDup = 0;
    for (const auto & o : owners) {
      if (o.second.size() < 2) continue;
      ++nDup;
      oops::Log::info() << "task " << rank << ": gidx " << o.first << " owned by nodes";
      for (const atlas::idx_t n : o.second) {
        oops::Log::info() << " " << n << " (ghost " << ghost(n) << ", " << lonlat(n, 0) << ", "
                          << lonlat(n, 1) << ")";
      }
      oops::Log::info() << std::endl;
    }
    long tot[4] = {nOwned, nOwnedGhostFlag, nDup, static_cast<long>(fs.size())};
    for (long & t : tot) comm.allReduceInPlace(t, eckit::mpi::sum());
    oops::Log::info() << "mesh check: " << tot[3] << " nodes, " << tot[0]
                      << " owned for atlas (gathered), " << tot[1]
                      << " of them flagged ghost, " << tot[2]
                      << " global indices owned twice; nb_nodes_global " << fs.nb_nodes_global()
                      << std::endl;
    const bool ok = tot[0] == fs.nb_nodes_global() && tot[1] == 0 && tot[2] == 0;
    oops::Log::info() << (ok ? "OK" : "FAILED") << std::endl;
    return ok ? 0 : 1;
  }

 private:
  std::string appname() const override { return "icemodel::MeshCheck"; }
};

}  // namespace icemodel

int main(int argc, char ** argv) {
  oops::Run run(argc, argv);
  icemodel::MeshCheck app;
  return run.execute(app);
}
