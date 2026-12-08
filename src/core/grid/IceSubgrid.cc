#include "grid/IceSubgrid.h"

#include <array>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "atlas/array.h"
#include "atlas/grid/Distribution.h"
#include "atlas/grid/Partitioner.h"
#include "atlas/grid/UnstructuredGrid.h"
#include "atlas/mesh.h"
#include "atlas/mesh/MeshBuilder.h"
#include "atlas/mesh/actions/BuildHalo.h"
#include "atlas/util/Config.h"
#include "eckit/config/LocalConfiguration.h"

namespace icemodel {

IceSubgrid::IceSubgrid(const IceMesh & full, const std::vector<char> & seed, int fringe) {
  if (fringe <= kEdgeReach) {
    throw std::runtime_error("IceSubgrid: the fringe must be more than "
                             + std::to_string(kEdgeReach) + " cells");
  }
  const eckit::mpi::Comm & comm = full.comm();
  const int npes = static_cast<int>(comm.size());
  const int rank = static_cast<int>(comm.rank());
  const int ni = full.grid().ni;
  const int nj = full.grid().nj;
  const bool fold = full.grid().fold;
  const long nCells = static_cast<long>(ni) * nj;

  // --- global wet and seed masks (every cell is owned by one task of the full grid) ---
  std::vector<int> code(nCells, 0);
  for (const idx_t n : full.ownedNodes()) {
    const long g = static_cast<long>(full.globalIndex(n)) - 1;
    const bool wet = full.tmask(n) > 0.5;
    code[g] = wet ? (seed[n] ? 3 : 1) : 4;  // 0: not on the full grid (land)
  }
  comm.allReduceInPlace(code.data(), code.size(), eckit::mpi::max());

  // --- fringe: breadth-first over the ocean, 4 neighbours, periodic in i, across the fold ---
  std::vector<int> dist(nCells, -1);
  std::vector<long> frontier;
  for (long g = 0; g < nCells; ++g) {
    if (code[g] == 1 || code[g] == 3) ++nWet_;
    if (code[g] == 3) {
      dist[g] = 0;
      frontier.push_back(g);
    }
  }
  nSeed_ = static_cast<long>(frontier.size());
  for (size_t head = 0; head < frontier.size(); ++head) {
    const long g = frontier[head];
    if (dist[g] >= fringe) continue;
    const int i = static_cast<int>(g % ni);
    const int j = static_cast<int>(g / ni);
    long nb[4] = {static_cast<long>(j) * ni + (i + 1) % ni,
                  static_cast<long>(j) * ni + (i - 1 + ni) % ni, -1, -1};
    if (j > 0) nb[2] = static_cast<long>(j - 1) * ni + i;
    if (j + 1 < nj) {
      nb[3] = static_cast<long>(j + 1) * ni + i;
    } else if (fold) {
      nb[3] = static_cast<long>(nj - 1) * ni + (ni - 1 - i);
    }
    for (const long m : nb) {
      if (m < 0 || (code[m] != 1 && code[m] != 3) || dist[m] >= 0) continue;
      dist[m] = dist[g] + 1;
      frontier.push_back(m);
    }
  }
  std::vector<long>().swap(frontier);
  // the land cells of the full grid around the active ocean cells: the positions of the U
  // points (and so the face lengths and U-cell areas) take the four T cells around them
  const int kLand = -2;
  for (long g = 0; g < nCells; ++g) {
    if (dist[g] < 0) continue;
    const int i = static_cast<int>(g % ni);
    const int j = static_cast<int>(g / ni);
    for (int dj = -1; dj <= 1; ++dj) {
      for (int di = -1; di <= 1; ++di) {
        int ii = ((i + di) % ni + ni) % ni;
        int jj = j + dj;
        if (jj < 0) continue;
        if (jj >= nj) {
          if (!fold) continue;
          ii = ni - 1 - ii;
          jj = nj - 1;
        }
        const long m = static_cast<long>(jj) * ni + ii;
        if (code[m] == 4 && dist[m] == -1) dist[m] = kLand;
      }
    }
  }
  // distance (8 neighbours, across the fold) from the ocean left out of the subgrid, up to
  // kEdgeReach: the cells whose stencils reach outside (8 neighbours, the corner U points'
  // cells, MPDATA's two cells) behave as next to a coast there
  std::vector<signed char> edgeDist(nCells, -1);
  {
    std::vector<long> front;
    for (long g = 0; g < nCells; ++g) {
      if ((code[g] == 1 || code[g] == 3) && dist[g] == -1) {
        edgeDist[g] = 0;
        front.push_back(g);
      }
    }
    for (size_t head = 0; head < front.size(); ++head) {
      const long g = front[head];
      if (edgeDist[g] >= kEdgeReach) continue;
      const int i = static_cast<int>(g % ni);
      const int j = static_cast<int>(g / ni);
      for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
          int ii = ((i + di) % ni + ni) % ni;
          int jj = j + dj;
          if (jj < 0) continue;
          if (jj >= nj) {
            if (!fold) continue;
            ii = ni - 1 - ii;
            jj = nj - 1;
          }
          const long m = static_cast<long>(jj) * ni + ii;
          if (edgeDist[m] >= 0) continue;
          edgeDist[m] = static_cast<signed char>(edgeDist[g] + 1);
          front.push_back(m);
        }
      }
    }
  }
  std::vector<int>().swap(code);

  // --- active points, ordered by (j, i) ---
  std::vector<long> active;
  std::vector<int> activeIdx(nCells, -1);
  for (long g = 0; g < nCells; ++g) {
    if (dist[g] == -1) continue;
    activeIdx[g] = static_cast<int>(active.size());
    active.push_back(g);
  }
  nActive_ = static_cast<long>(active.size());
  const int nAct = static_cast<int>(nActive_);

  // coordinates of the active points, from their owners on the full grid
  std::vector<double> ll(2 * static_cast<size_t>(nAct), 0.0);
  for (const idx_t n : full.ownedNodes()) {
    const int k = activeIdx[static_cast<long>(full.globalIndex(n)) - 1];
    if (k < 0) continue;
    ll[2 * k] = full.lon(n);
    ll[2 * k + 1] = full.lat(n);
  }
  comm.allReduceInPlace(ll.data(), ll.size(), eckit::mpi::sum());

  // --- partition: atlas equal_regions, computed by every task on its own (as i-JEDI does, to
  // avoid atlas's 32-bit overflow of points * tasks) ---
  std::vector<int> partOf(nAct);
  {
    std::vector<atlas::PointXY> pts(nAct);
    for (int k = 0; k < nAct; ++k) pts[k] = atlas::PointXY(ll[2 * k], ll[2 * k + 1]);
    const atlas::UnstructuredGrid ugrid(std::move(pts));
    const std::string selfComm = "icemodel_subgrid_partition_self";
    comm.split(rank, selfComm);
    atlas::util::Config partConf;
    partConf.set("type", "equal_regions");
    partConf.set("partitions", npes);
    partConf.set("mpi_comm", selfComm);
    const atlas::grid::Distribution distr = atlas::grid::Partitioner(partConf).partition(ugrid);
    eckit::mpi::deleteComm(selfComm);
    for (int k = 0; k < nAct; ++k) partOf[k] = distr.partition(k);
    ownedMin_ = static_cast<int>(distr.min_pts());
    ownedMax_ = static_cast<int>(distr.max_pts());
  }

  // --- ghosts: active neighbours of the owned points on other tasks, and the fold seam ---
  auto flat = [ni](int i, int j) { return static_cast<long>(j) * ni + i; };
  std::vector<int> ghostK;
  std::unordered_map<int, int> ghostSeen;
  auto addGhost = [&](long g) {
    if (g < 0 || g >= nCells) return;
    const int k = activeIdx[g];
    if (k < 0 || partOf[k] == rank) return;
    if (ghostSeen.emplace(k, static_cast<int>(ghostK.size())).second) ghostK.push_back(k);
  };
  std::vector<int> ownedK;
  for (int k = 0; k < nAct; ++k) {
    if (partOf[k] != rank) continue;
    ownedK.push_back(k);
    const int i = static_cast<int>(active[k] % ni);
    const int j = static_cast<int>(active[k] / ni);
    const int im = (i - 1 + ni) % ni, ip = (i + 1) % ni;
    const int nbI[8] = {im, ip, i, i, im, ip, im, ip};
    const int nbJ[8] = {j, j, j - 1, j + 1, j - 1, j - 1, j + 1, j + 1};
    for (int d = 0; d < 8; ++d) {
      if (nbJ[d] < 0 || nbJ[d] >= nj) continue;
      addGhost(flat(nbI[d], nbJ[d]));
    }
    if (fold && j == nj - 1) {
      if (2 * (i + 1) < ni) {
        addGhost(flat(ni - 2 - i, j));
        addGhost(flat(ni - 1 - i, j));
      }
      const int i1 = i + 1;
      if (i1 < ni && 2 * i1 < ni) addGhost(flat(ni - 1 - i1, j));
    }
  }
  // local index of every active point on its owner (all tasks know the partition)
  std::vector<int> ownerLocal(nAct);
  {
    std::vector<int> cnt(npes, 0);
    for (int k = 0; k < nAct; ++k) ownerLocal[k] = cnt[partOf[k]]++;
  }

  // --- quads of four active corners (owned SW corner), and the fold quads ---
  auto isActive = [&](int i, int j) { return activeIdx[flat(i, j)] >= 0; };
  std::vector<std::array<atlas::gidx_t, 4>> quads;
  for (const int k : ownedK) {
    const int i = static_cast<int>(active[k] % ni);
    const int j = static_cast<int>(active[k] / ni);
    if (j + 1 >= nj) continue;
    const int i1 = (i + 1) % ni;
    if (!isActive(i1, j) || !isActive(i1, j + 1) || !isActive(i, j + 1)) continue;
    quads.push_back({flat(i, j) + 1, flat(i1, j) + 1, flat(i1, j + 1) + 1, flat(i, j + 1) + 1});
  }
  if (fold) {
    const int j = nj - 1;
    for (const int k : ownedK) {
      if (active[k] / ni != j) continue;
      const int i = static_cast<int>(active[k] % ni);
      if (2 * (i + 1) >= ni) continue;
      const int i1 = i + 1, ne = ni - 2 - i, nw = ni - 1 - i;
      if (ne < 0 || !isActive(i1, j) || !isActive(ne, j) || !isActive(nw, j)) continue;
      quads.push_back({flat(i, j) + 1, flat(i1, j) + 1, flat(ne, j) + 1, flat(nw, j) + 1});
    }
  }
  std::vector<atlas::gidx_t> quadGidx(quads.size());
  {
    std::vector<int> perTask(npes);
    comm.allGather(static_cast<int>(quads.size()), perTask.begin(), perTask.end());
    long offset = 0;
    for (int r = 0; r < rank; ++r) offset += perTask[r];
    for (size_t q = 0; q < quads.size(); ++q) quadGidx[q] = offset + static_cast<long>(q) + 1;
  }

  // --- atlas mesh and function space ---
  const size_t nTotal = ownedK.size() + ghostK.size();
  std::vector<double> lons(nTotal), lats(nTotal);
  std::vector<int> ghosts(nTotal, 0), partitions(nTotal, rank);
  std::vector<atlas::gidx_t> gidx(nTotal);
  std::vector<idx_t> remote(nTotal);
  for (size_t n = 0; n < nTotal; ++n) {
    const bool own = n < ownedK.size();
    const int k = own ? ownedK[n] : ghostK[n - ownedK.size()];
    lons[n] = ll[2 * k];
    lats[n] = ll[2 * k + 1];
    gidx[n] = active[k] + 1;
    remote[n] = static_cast<idx_t>(ownerLocal[k] + 1);
    if (!own) {
      ghosts[n] = 1;
      partitions[n] = partOf[k];
    }
  }
  eckit::LocalConfiguration meshConf;
  meshConf.set("mpi_comm", comm.name());
  const atlas::mesh::MeshBuilder builder;
  atlas::Mesh mesh = builder(lons, lats, ghosts, gidx, remote, 1, partitions, {}, {}, quads,
                             quadGidx, meshConf);
  atlas::mesh::actions::build_halo(mesh, 1);
  fs_ = atlas::functionspace::NodeColumns(mesh, atlas::util::Config("mpi_comm", comm.name()));

  // --- the IceMesh of the subgrid, with the metrics of the full grid ---
  // the subgrid's function space numbers its nodes j * ni + i + 1, the full grid's may not
  toSub_ = std::make_unique<NodeRedistribution>(full.functionSpace(), fs_, true,
                                                &full.globalIndices(), nullptr);
  atlas::FieldSet fullM, subM;
  const char * names[4] = {"areaT", "dxT", "dyT", "wet"};
  for (const char * name : names) {
    fullM.add(full.createField(name, 1));
    subM.add(fs_.createField<double>(atlas::option::name(name) | atlas::option::levels(1)));
  }
  {
    auto a = atlas::array::make_view<double, 2>(fullM.field("areaT"));
    auto x = atlas::array::make_view<double, 2>(fullM.field("dxT"));
    auto y = atlas::array::make_view<double, 2>(fullM.field("dyT"));
    auto w = atlas::array::make_view<double, 2>(fullM.field("wet"));
    for (idx_t n = 0; n < full.nNodes(); ++n) {
      a(n, 0) = full.areaT(n);
      x(n, 0) = full.dxT(n);
      y(n, 0) = full.dyT(n);
      w(n, 0) = full.tmask(n);
    }
  }
  toSub_->execute(fullM, subM);
  const idx_t nn = fs_.size();
  auto column = [&](const char * name) {
    const auto v = atlas::array::make_view<const double, 2>(subM.field(name));
    std::vector<double> out(nn);
    for (idx_t n = 0; n < nn; ++n) out[n] = v(n, 0);
    return out;
  };
  mesh_ = std::make_unique<IceMesh>(fs_, full.grid(), column("areaT"), column("dxT"),
                                    column("dyT"), column("wet"));
  toFull_ = std::make_unique<NodeRedistribution>(fs_, full.functionSpace(), false, nullptr,
                                                 &full.globalIndices());

  edgeZone_.assign(nn, 0);
  for (idx_t n = 0; n < nn; ++n) {
    const long g = static_cast<long>(mesh_->globalIndex(n)) - 1;
    edgeZone_[n] = edgeDist[g] > 0 ? 1 : 0;
  }
}

}  // namespace icemodel
