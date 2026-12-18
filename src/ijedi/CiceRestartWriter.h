#pragma once

#include <string>
#include <utility>
#include <vector>

#include "atlas/field.h"

namespace ijedi {
class Geometry;
}

namespace icemodel {

/// In-place update of a CICE restart (any NetCDF format) from fields on the nodes of the i-JEDI
/// MOM6 geometry.
///
/// Level l of a field is written to variable target[l].first, at category target[l].second of
/// its (ncat, nj, ni) layout, or to its (nj, ni) layout when the category is -1. Each task reads
/// its MOM6 block of the variables, overwrites the points held by the JEDI nodes (the geometry's
/// gatherFromJedi exchange plan), and task 0 writes every task's block in one open of the file. Points without a
/// node keep their values.
///
/// This replaces the cice io's write (IoCICE::write), which fails in the i-JEDI build used here
/// (see docs/ijedi-wishlist.md).
class CiceRestartWriter {
 public:
  using Target = std::vector<std::pair<std::string, int>>;
  CiceRestartWriter(const ijedi::Geometry &, const std::string & path);
  void add(const atlas::Field & field, const Target & target);
  void write() const;

 private:
  const ijedi::Geometry & geom_;
  std::string path_;
  std::vector<std::pair<atlas::Field, Target>> items_;
};

}  // namespace icemodel
