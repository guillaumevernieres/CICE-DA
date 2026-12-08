#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "forcing/Forcing.h"
#include "grid/IceSubgrid.h"

namespace icemodel {

/// A forcing source on the full grid, delivered on the subgrid: the records are read on the
/// full mesh and copied to the subgrid nodes (same values, no interpolation).
///
/// Ocean cells outside the subgrid where the ocean gives freezing potential (frzmlt > 0) would
/// grow ice in a run on the full grid: they are counted for each record read.
class SubgridForcing : public ForcingSource {
 public:
  SubgridForcing(std::shared_ptr<const ForcingSource> inner, const IceMesh & full,
                 const IceSubgrid & sub);
  Time previous(Time t) const override { return inner_->previous(t); }
  Time next(Time t) const override { return inner_->next(t); }
  std::vector<std::string> read(Time t, atlas::FieldSet & out) const override;

  /// Freezing outside the subgrid in the records read since the last call (global): number of
  /// ocean cells with frzmlt > 0 and the largest frzmlt (W/m^2); resets the counts
  struct Outside {
    long cells = 0;
    double maxFrzmlt = 0.0;
  };
  Outside takeOutside() const;

 private:
  std::shared_ptr<const ForcingSource> inner_;
  const IceMesh & full_;
  const IceSubgrid & sub_;
  mutable std::map<std::string, atlas::Field> fullFields_;
  mutable Outside outside_;
};

}  // namespace icemodel
