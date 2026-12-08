#pragma once

#include <string>
#include <vector>

#include "eckit/config/LocalConfiguration.h"

#include "state/IceState.h"

namespace ijedi {
class Geometry;
}

namespace icemodel {

/// The CICE restart variables that are not i-JEDI State fields, read and updated in place
/// through i-JEDI's cice io (IoCICE, "field io names"):
///   U points: uvel, vvel, iceumask           (U(i, j) is stored on node (i, j), see IceMesh)
///   T-cell corners: stressp_1..4, stressm_1..4, stress12_1..4
///   per category: iage, alvl, vlvl, dhs, ffrac (when the restart has the tracer)
///   2-D: scale_factor, coszen, swvdr, swvdf, swidr, swidf, strocnxT, strocnyT, fsnow
/// The fold row's right half of U fields is written as minus its left twin (CICE's tripole).
class CiceDynRestart {
 public:
  /// io: {datapath, restart_file}; variables: subset of the names above to read and write
  /// (all of them by default)
  CiceDynRestart(const ijedi::Geometry &, const eckit::LocalConfiguration & io,
                 const std::vector<std::string> & variables = {});

  static const std::vector<std::string> & allVariables();
  void read(IceState &) const;
  /// The restart file must exist (IoCICE updates it in place)
  void write(IceState &) const;

 private:
  void makeFields(const IceState &, atlas::FieldSet &, eckit::LocalConfiguration & names) const;
  const ijedi::Geometry & geom_;
  eckit::LocalConfiguration io_;
  std::vector<std::string> variables_;
};

}  // namespace icemodel
