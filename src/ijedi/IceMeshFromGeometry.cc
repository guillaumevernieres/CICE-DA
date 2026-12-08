#include "IceMeshFromGeometry.h"

#include <vector>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "eckit/exception/Exceptions.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"

#include "column/IcepackColumns.h"

namespace icemodel {

const ijedi::GeometryMOM6 & mom6Geometry(const ijedi::Geometry & geom) {
  const auto * mom6 = dynamic_cast<const ijedi::GeometryMOM6 *>(&geom.geometryImpl());
  if (mom6 == nullptr) {
    throw eckit::UserError("icemodel: the sea-ice model needs a MOM6 geometry", Here());
  }
  return *mom6;
}

std::unique_ptr<IceMesh> iceMeshFromGeometry(const ijedi::Geometry & geom) {
  const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom);
  const atlas::functionspace::NodeColumns fs(geom.functionSpace());
  const idx_t nn = fs.size();
  auto column = [&](const std::string & name) {
    const auto v = atlas::array::make_view<const double, 2>(geom.fields().field(name));
    std::vector<double> out(nn);
    for (idx_t n = 0; n < nn; ++n) out[n] = v(n, 0);
    return out;
  };
  IceMesh::Grid grid;
  grid.ni = mom6.niEff();
  grid.nj = mom6.njEff();
  grid.fold = mom6.hasFold();
  const double omega = 7.292e-5;  // Earth rotation rate (CICE ice_constants)
  return std::make_unique<IceMesh>(fs, grid, column("areaT"), column("dxT"), column("dyT"),
                                   column("mask2d"), omega, 6371229.0,
                                   &mom6.activeFlatIndex());
}

}  // namespace icemodel
