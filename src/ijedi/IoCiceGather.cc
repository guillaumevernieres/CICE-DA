#include "IoCiceGather.h"

#include <algorithm>
#include <string>
#include <vector>

#include "oops/util/Logger.h"

#include "ijedi/Geometry/mom6/GeometryMOM6.h"

#include "CiceRestartWriter.h"
#include "IceMeshFromGeometry.h"
#include "StateMapper.h"

namespace icemodel {

void IoCiceGather::write(const atlas::FieldSet & fset, const eckit::LocalConfiguration & ioNames,
                         const eckit::LocalConfiguration &) const {
  const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom_);
  IceDims dims;
  dims.ncat = mom6.nSeaIceCategories();
  dims.nilyr = mom6.nSeaIceLayers();
  dims.nslyr = mom6.nSnowLayers();
  const StateMapper mapper(dims);
  const std::vector<std::string> names = mapper.variableNames();
  CiceRestartWriter writer(geom_, path_);
  for (const auto & f : fset) {
    if (std::find(names.begin(), names.end(), f.name()) == names.end() && ioNames.has(f.name())
        && f.shape(1) == 1) {
      // a one-level field mapped by field io names: the existing (nj, ni) variable of that name
      writer.add(f, {{ioNames.getString(f.name()), -1}});
      continue;
    }
    if (std::find(names.begin(), names.end(), f.name()) == names.end()) {
      oops::Log::info() << "IoCiceGather: " << f.name() << " is not written" << std::endl;
      continue;
    }
    writer.add(f, mapper.ciceTargets(f.name()));
  }
  writer.write();
  oops::Log::info() << "IoCiceGather: updated " << path_ << std::endl;
}

void registerIceIo() {
  static ijedi::IoMaker<IoCiceGather> maker("cice gather");
}

}  // namespace icemodel
