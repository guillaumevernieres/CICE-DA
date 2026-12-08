#pragma once

#include <memory>
#include <vector>

#include "atlas/functionspace/NodeColumns.h"

#include "grid/IceMesh.h"
#include "grid/NodeRedistribution.h"

namespace icemodel {

/// The part of the grid where the model runs: the seed cells (ice, open ocean that may freeze)
/// and the ocean cells within `fringe` cells of them, decomposed evenly over the tasks.
///
/// The decomposition and the atlas mesh are built as i-JEDI builds its MOM6 function space
/// (GeometryMOM6::buildJediFunctionSpace): the points ordered by (j, i), atlas "equal_regions"
/// partition, ghosts from the 8 neighbours and the tripole fold, quads of four active corners
/// (fold quads included), MeshBuilder and a halo of 1. The IceMesh on it has the same stencils
/// as the full one; a cell outside the subgrid is absent, i.e. treated as land, so the fringe
/// must keep the ice away from the subgrid's edge.
class IceSubgrid {
 public:
  /// seed: per node of the full mesh (owned nodes are used); fringe > kEdgeReach
  IceSubgrid(const IceMesh & full, const std::vector<char> & seed, int fringe);

  const IceMesh & mesh() const { return *mesh_; }
  /// full -> subgrid (every subgrid node is on the full grid) and subgrid -> full
  const NodeRedistribution & toSub() const { return *toSub_; }
  const NodeRedistribution & toFull() const { return *toFull_; }
  /// Cells whose stencils reach outside the subgrid (8 neighbours, corner U points, MPDATA's
  /// two cells) are within kEdgeReach cells (8-neighbour distance) of the ocean left out
  static constexpr int kEdgeReach = 3;
  /// Per node of the subgrid mesh: 1 within kEdgeReach cells of the ocean left out. Ice there
  /// no longer evolves as on the full grid (the subgrid's edge acts as a coast).
  const std::vector<char> & edgeZone() const { return edgeZone_; }

  long nActive() const { return nActive_; }
  long nSeed() const { return nSeed_; }
  long nWet() const { return nWet_; }
  int ownedMin() const { return ownedMin_; }
  int ownedMax() const { return ownedMax_; }

 private:
  atlas::functionspace::NodeColumns fs_;
  std::unique_ptr<IceMesh> mesh_;
  std::unique_ptr<NodeRedistribution> toSub_, toFull_;
  std::vector<char> edgeZone_;
  long nActive_ = 0, nSeed_ = 0, nWet_ = 0;
  int ownedMin_ = 0, ownedMax_ = 0;
};

}  // namespace icemodel
