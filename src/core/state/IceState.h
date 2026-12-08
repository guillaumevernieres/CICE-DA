#pragma once

#include <string>
#include <vector>

#include "atlas/field.h"

#include "grid/IceMesh.h"

namespace icemodel {

struct IceDims {
  int ncat = 5;
  int nilyr = 7;
  int nslyr = 1;
};

/// The prognostic state, as atlas fields on the mesh nodes (structure of arrays).
///
/// Per category (levels = ncat): aicen, vicen, vsnon (grid-cell means), Tsfcn, the optional
/// tracers iage, alvl, vlvl, apnd, hpnd, ipnd, and the level-pond diagnostics dhs, ffrac (kept in
/// the CICE restart). Layers (level = n * nlayers + k, k = 0 the top layer): qice, sice
/// (nilyr), qsno (nslyr). Units and conventions are those of the CICE restart.
///
/// Velocities (uvel, vvel, m/s, in the grid (i, j) frame) live on the U points, stored on the
/// SW node of their quad (IceMesh), with iceumask (1 where the momentum equation was solved). Stresses (stressp, stressm, stress12, N/m) have four levels,
/// the corners NE, NW, SW, SE of the T cell (CICE's _1.._4).
///
/// The restart fields of the coupling and radiation (scale_factor, coszen, swvdr, swvdf, swidr,
/// swidf, strocnxT, strocnyT, fsnow) are carried so that a restart written by the model
/// continues as CICE would.
class IceState {
 public:
  IceState(const IceMesh &, const IceDims &);

  const IceDims & dims() const { return dims_; }
  const IceMesh & mesh() const { return mesh_; }

  atlas::FieldSet & fields() { return fields_; }
  const atlas::FieldSet & fields() const { return fields_; }
  atlas::Field & field(const std::string & name) { return fields_.field(name); }
  const atlas::Field & field(const std::string & name) const { return fields_.field(name); }
  bool has(const std::string & name) const { return fields_.has(name); }

  /// Names of the per-category, per-layer and 2-D fields
  static const std::vector<std::string> & categoryFields();
  static const std::vector<std::string> & stressFields();
  static const std::vector<std::string> & restartExtras();

  void haloExchange();
  /// Velocity of the right-half fold U points from their left twins (for output)
  void fillFoldTwins();

 private:
  const IceMesh & mesh_;
  IceDims dims_;
  atlas::FieldSet fields_;
};

}  // namespace icemodel
