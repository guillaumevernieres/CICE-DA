#pragma once

#include <ostream>

#include "ijedi/Io/cice/IoCICE.h"

namespace icemodel {

/// i-JEDI io "cice gather": the cice io (IoCICE) whose write goes through CiceRestartWriter
/// (IoCICE::write fails in the i-JEDI build used here, docs/ijedi-wishlist.md #1). Reads are
/// IoCICE's. A write updates the sea-ice State fields of an existing restart in place (the
/// workflow stages it, e.g. a copy of the background restart, so the variables that are not
/// State fields keep the background's values). Other fields are skipped, except one-level fields
/// mapped by "field io names", written to the existing (nj, ni) variable of that name (e.g. the
/// displacement of a displacement analysis).
class IoCiceGather : public ijedi::IoCICE {
 public:
  typedef ijedi::IoCICEParameters Parameters_;
  IoCiceGather(const ijedi::Geometry & geom, const Parameters_ & params)
      : ijedi::IoCICE(geom, params), geom_(geom),
        path_(params.datapath.value() + "/" + params.restart_file.value()) {}
  void write(const atlas::FieldSet &, const eckit::LocalConfiguration &,
             const eckit::LocalConfiguration &) const override;

 private:
  void print(std::ostream & os) const override { os << "icemodel::IoCiceGather " << path_; }
  const ijedi::Geometry & geom_;
  std::string path_;
};

/// Adds "cice gather" to i-JEDI's io factory
void registerIceIo();

}  // namespace icemodel
