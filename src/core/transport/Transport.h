#pragma once

#include <vector>

#include "grid/IceMesh.h"
#include "state/IceState.h"
#include "column/IcepackColumns.h"

namespace icemodel {

/// Horizontal transport of the conserved ice quantities by the ice velocity.
class Transport {
 public:
  virtual ~Transport() = default;
  /// Advance the state over dt with the velocities in the state (whose halo must be up to
  /// date). Only the owned nodes are read and updated: the state's halo is left as it was.
  /// Returns the number of substeps used.
  virtual int step(IceState &, double dt) const = 0;
};

}  // namespace icemodel
