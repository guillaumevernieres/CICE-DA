#pragma once

#include <string>
#include <vector>

#include "atlas/field.h"
#include "atlas/functionspace/NodeColumns.h"
#include "eckit/mpi/Comm.h"

namespace icemodel {

using idx_t = atlas::idx_t;

/// Copy of node fields between two NodeColumns of the same grid with different point sets or
/// decompositions, matched by global index (no interpolation): every owned node of the
/// destination takes the value of the owned node of the source with its global index; the
/// destination's halo is then exchanged.
///
/// The send and receive lists are set up once, through a rendezvous on the global index (task
/// (g - 1) mod P holds the owner of g), so that no task needs a global array.
class NodeRedistribution {
 public:
  /// requireAll: every owned destination node must exist in the source (throws otherwise);
  /// without it, destination nodes absent from the source keep their values.
  /// srcGidx, dstGidx: the global index of every node of src, dst, when it is not the function
  /// space's (e.g. IceMesh::globalIndices() of a mesh built with a compact numbering)
  NodeRedistribution(const atlas::functionspace::NodeColumns & src,
                     const atlas::functionspace::NodeColumns & dst, bool requireAll,
                     const std::vector<atlas::gidx_t> * srcGidx = nullptr,
                     const std::vector<atlas::gidx_t> * dstGidx = nullptr);

  /// Copy the fields of dst (all, or those named) from the fields of src with the same name
  /// and number of levels, and exchange the halo of dst
  void execute(const atlas::FieldSet & src, atlas::FieldSet & dst) const;
  void execute(const atlas::FieldSet & src, atlas::FieldSet & dst,
               const std::vector<std::string> & names) const;

  /// Per destination node: 1 if it is owned and receives a value
  const std::vector<char> & covered() const { return covered_; }
  /// Number of owned destination nodes that receive a value (this task)
  idx_t nCovered() const { return static_cast<idx_t>(recvNodes_.size()); }

 private:
  atlas::functionspace::NodeColumns dst_;
  const eckit::mpi::Comm & comm_;
  std::vector<int> sendCounts_, sendDispls_, recvCounts_, recvDispls_;  // in nodes
  std::vector<idx_t> sendNodes_;  // source nodes, by destination task
  std::vector<idx_t> recvNodes_;  // destination nodes, by source task
  std::vector<char> covered_;
};

}  // namespace icemodel
