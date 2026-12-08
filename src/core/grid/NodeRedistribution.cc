#include "grid/NodeRedistribution.h"

#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "atlas/array.h"
#include "atlas/mesh/Nodes.h"

namespace icemodel {

namespace {
using gidx_t = atlas::gidx_t;

void ownedNodes(const atlas::functionspace::NodeColumns & fs, const std::vector<gidx_t> * given,
                std::vector<idx_t> & nodes, std::vector<long> & gidx) {
  const auto gi = atlas::array::make_view<gidx_t, 1>(fs.nodes().global_index());
  const auto gh = atlas::array::make_view<int, 1>(fs.nodes().ghost());
  if (given != nullptr && static_cast<idx_t>(given->size()) != fs.size()) {
    throw std::invalid_argument("NodeRedistribution: global indices do not match the nodes");
  }
  for (idx_t n = 0; n < fs.size(); ++n) {
    if (gh(n) != 0) continue;
    nodes.push_back(n);
    gidx.push_back(static_cast<long>(given == nullptr ? gi(n) : (*given)[n]));
  }
}
}  // namespace

// -------------------------------------------------------------------------------------------------
NodeRedistribution::NodeRedistribution(const atlas::functionspace::NodeColumns & src,
                                       const atlas::functionspace::NodeColumns & dst,
                                       bool requireAll,
                                       const std::vector<gidx_t> * srcGidx,
                                       const std::vector<gidx_t> * dstGidx)
    : dst_(dst), comm_(eckit::mpi::comm(dst.mpi_comm().c_str())) {
  const int P = static_cast<int>(comm_.size());
  auto home = [P](long g) { return static_cast<int>((g - 1) % P); };
  using Lists = std::vector<std::vector<long>>;

  // 1. the owners of the source nodes register with the home task of each global index
  std::vector<idx_t> srcNodes, dstNodes;
  std::vector<long> srcG, dstG;
  ownedNodes(src, srcGidx, srcNodes, srcG);
  ownedNodes(dst, dstGidx, dstNodes, dstG);
  Lists reg(P), regIn(P);
  for (size_t k = 0; k < srcNodes.size(); ++k) {
    reg[home(srcG[k])].push_back(srcG[k]);
    reg[home(srcG[k])].push_back(static_cast<long>(srcNodes[k]));
  }
  comm_.allToAll(reg, regIn);
  std::unordered_map<long, std::pair<long, long>> owner;  // g -> (task, local node)
  for (int r = 0; r < P; ++r) {
    for (size_t k = 0; k + 1 < regIn[r].size(); k += 2) owner[regIn[r][k]] = {r, regIn[r][k + 1]};
  }
  Lists().swap(reg);
  Lists(P).swap(regIn);

  // 2. the destination tasks ask the home tasks where their owned nodes live
  Lists req(P), reqIn(P), rep(P), repIn(P);
  for (size_t k = 0; k < dstNodes.size(); ++k) req[home(dstG[k])].push_back(dstG[k]);
  comm_.allToAll(req, reqIn);
  for (int r = 0; r < P; ++r) {
    for (const long g : reqIn[r]) {
      const auto it = owner.find(g);
      rep[r].push_back(it == owner.end() ? -1 : it->second.first);
      rep[r].push_back(it == owner.end() ? -1 : it->second.second);
    }
  }
  comm_.allToAll(rep, repIn);

  // 3. each destination task asks the owners for their nodes; both sides keep the order
  std::vector<size_t> pos(P, 0);
  Lists want(P), wantIn(P);
  std::vector<std::vector<idx_t>> recvBy(P);
  long missing = 0;
  for (size_t k = 0; k < dstNodes.size(); ++k) {
    const int h = home(dstG[k]);
    const long o = repIn[h][2 * pos[h]];
    const long l = repIn[h][2 * pos[h] + 1];
    ++pos[h];
    if (o < 0) {
      ++missing;
      continue;
    }
    want[o].push_back(l);
    recvBy[o].push_back(dstNodes[k]);
  }
  comm_.allReduceInPlace(missing, eckit::mpi::sum());
  if (requireAll && missing > 0) {
    throw std::runtime_error("NodeRedistribution: " + std::to_string(missing)
                             + " destination nodes are not in the source");
  }
  comm_.allToAll(want, wantIn);

  sendCounts_.assign(P, 0);
  sendDispls_.assign(P, 0);
  recvCounts_.assign(P, 0);
  recvDispls_.assign(P, 0);
  for (int r = 0; r < P; ++r) {
    sendDispls_[r] = static_cast<int>(sendNodes_.size());
    for (const long l : wantIn[r]) sendNodes_.push_back(static_cast<idx_t>(l));
    sendCounts_[r] = static_cast<int>(wantIn[r].size());
    recvDispls_[r] = static_cast<int>(recvNodes_.size());
    recvNodes_.insert(recvNodes_.end(), recvBy[r].begin(), recvBy[r].end());
    recvCounts_[r] = static_cast<int>(recvBy[r].size());
  }
  covered_.assign(dst.size(), 0);
  for (const idx_t n : recvNodes_) covered_[n] = 1;
}

// -------------------------------------------------------------------------------------------------
void NodeRedistribution::execute(const atlas::FieldSet & src, atlas::FieldSet & dst) const {
  std::vector<std::string> names;
  for (const auto & f : dst) names.push_back(f.name());
  execute(src, dst, names);
}

void NodeRedistribution::execute(const atlas::FieldSet & src, atlas::FieldSet & dst,
                                 const std::vector<std::string> & names) const {
  const int P = static_cast<int>(comm_.size());
  std::vector<atlas::array::ArrayView<const double, 2>> sv;
  std::vector<atlas::array::ArrayView<double, 2>> dv;
  atlas::FieldSet exchanged;
  int nlev = 0;
  for (const auto & name : names) {
    if (!src.has(name)) throw std::runtime_error("NodeRedistribution: no source field " + name);
    sv.push_back(atlas::array::make_view<const double, 2>(src.field(name)));
    dv.push_back(atlas::array::make_view<double, 2>(dst.field(name)));
    if (sv.back().shape(1) != dv.back().shape(1)) {
      throw std::runtime_error("NodeRedistribution: " + name + " has different levels");
    }
    nlev += static_cast<int>(dv.back().shape(1));
    exchanged.add(dst.field(name));
  }
  if (nlev == 0) return;

  std::vector<double> sendBuf(sendNodes_.size() * nlev), recvBuf(recvNodes_.size() * nlev);
  const idx_t ns = static_cast<idx_t>(sendNodes_.size());
#pragma omp parallel for schedule(static)
  for (idx_t k = 0; k < ns; ++k) {
    double * b = &sendBuf[static_cast<size_t>(k) * nlev];
    const idx_t n = sendNodes_[k];
    for (const auto & v : sv) {
      for (idx_t l = 0; l < v.shape(1); ++l) *b++ = v(n, l);
    }
  }
  std::vector<int> sc(P), sd(P), rc(P), rd(P);
  for (int r = 0; r < P; ++r) {
    sc[r] = sendCounts_[r] * nlev;
    sd[r] = sendDispls_[r] * nlev;
    rc[r] = recvCounts_[r] * nlev;
    rd[r] = recvDispls_[r] * nlev;
  }
  comm_.allToAllv(sendBuf.data(), sc.data(), sd.data(), recvBuf.data(), rc.data(), rd.data());
  const idx_t nr = static_cast<idx_t>(recvNodes_.size());
#pragma omp parallel for schedule(static)
  for (idx_t k = 0; k < nr; ++k) {
    const double * b = &recvBuf[static_cast<size_t>(k) * nlev];
    const idx_t n = recvNodes_[k];
    for (auto & v : dv) {
      for (idx_t l = 0; l < v.shape(1); ++l) v(n, l) = *b++;
    }
  }
  dst_.haloExchange(exchanged);
}

}  // namespace icemodel
