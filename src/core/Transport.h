#pragma once

#include <vector>

#include "IceMesh.h"
#include "IceState.h"
#include "IcepackColumns.h"

namespace icemodel {

/// Horizontal transport of the conserved ice quantities by the ice velocity.
class Transport {
 public:
  virtual ~Transport() = default;
  /// Advance the state over dt with the velocities in the state. Owned nodes are updated and
  /// the state's halo is exchanged. Returns the number of substeps used.
  virtual int step(IceState &, double dt) const = 0;
};

}  // namespace icemodel
