#pragma once

#include <memory>

#include "grid/IceMesh.h"

namespace ijedi {
class Geometry;
class GeometryMOM6;
}

namespace icemodel {

/// The MOM6 part of an i-JEDI geometry (throws if the geometry is not MOM6)
const ijedi::GeometryMOM6 & mom6Geometry(const ijedi::Geometry &);

/// IceMesh on the nodes of an i-JEDI MOM6 geometry: its function space, its grid (niEff, njEff,
/// fold) and its areaT, dxT, dyT and mask2d fields. Read-only use of the geometry.
std::unique_ptr<IceMesh> iceMeshFromGeometry(const ijedi::Geometry &);

}  // namespace icemodel
