#include "forcing/SubgridForcing.h"

#include <algorithm>
#include <utility>

#include "atlas/array.h"

namespace icemodel {

SubgridForcing::SubgridForcing(std::shared_ptr<const ForcingSource> inner, const IceMesh & full,
                               const IceSubgrid & sub)
    : inner_(std::move(inner)), full_(full), sub_(sub) {}

std::vector<std::string> SubgridForcing::read(Time t, atlas::FieldSet & out) const {
  atlas::FieldSet fullSet;
  for (const auto & f : out) {
    auto it = fullFields_.find(f.name());
    if (it == fullFields_.end()) {
      it = fullFields_.emplace(f.name(), full_.createField(f.name(), 1)).first;
    }
    atlas::array::make_view<double, 2>(it->second).assign(0.0);
    fullSet.add(it->second);
  }
  const std::vector<std::string> present = inner_->read(t, fullSet);
  sub_.toSub().execute(fullSet, out, present);

  if (std::find(present.begin(), present.end(), "frzmlt") != present.end()) {
    const auto fz = atlas::array::make_view<const double, 2>(fullSet.field("frzmlt"));
    const auto & inSub = sub_.toFull().covered();
    long cells = 0;
    double maxF = 0.0;
    for (const idx_t n : full_.ownedNodes()) {
      if (inSub[n] || full_.tmask(n) < 0.5 || fz(n, 0) <= 0.0) continue;
      ++cells;
      maxF = std::max(maxF, fz(n, 0));
    }
    outside_.cells += cells;
    outside_.maxFrzmlt = std::max(outside_.maxFrzmlt, maxF);
  }
  return present;
}

SubgridForcing::Outside SubgridForcing::takeOutside() const {
  Outside o = outside_;
  outside_ = Outside();
  const eckit::mpi::Comm & comm = full_.comm();
  comm.allReduceInPlace(o.cells, eckit::mpi::sum());
  comm.allReduceInPlace(o.maxFrzmlt, eckit::mpi::max());
  return o;
}

}  // namespace icemodel
