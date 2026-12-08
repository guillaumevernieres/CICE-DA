#pragma once

#include <string>

#include "eckit/mpi/Comm.h"

#include "state/IceState.h"

namespace icemodel {

/// Counts of what repairState changed (category values, i.e. (node, category) pairs)
struct RepairReport {
  long negative = 0;      // negative area, ice or snow volume set to 0
  long overfull = 0;      // nodes where the categories' areas summed to more than 1
  long emptied = 0;       // categories with an area below the minimum, emptied
  long noVolume = 0;      // categories with area and no ice volume: volume given
  long newTracers = 0;    // of those, categories that had no ice tracers: tracers given
  long noTracers = 0;     // categories with ice volume and no ice tracers: tracers given
  long snowNoEnthalpy = 0;  // categories with snow and no (negative) snow enthalpy: given it
  long thin = 0;          // categories thinner than Icepack's hi_min: volume raised to it
  long rebinned = 0;      // categories moved to the category of their thickness
  void allReduce(const eckit::mpi::Comm &);
  std::string str() const;
};

/// Makes an analysed state one Icepack can step, the variables of the analysis (aicen, vicen,
/// vsnon) having been changed without regard to their bounds:
///   - aicen, vicen, vsnon >= 0, and the areas of a node scaled to sum to 1 at most (sums above
///     1 by less than 1e-12, round-off of an earlier scaling, are left)
///   - a category with an area below minArea is emptied (area, volumes, ponds, tracers zero,
///     Tsfcn kept)
///   - a category with area and no ice volume (ice the analysis created) gets the volume
///     aicen h, h the middle of the category's thickness range (Icepack's bounds), no snow;
///     its tracers, if it had none (every layer's enthalpy above -1e6 J/m^3: zero, or zero plus
///     an increment's round-off), are those of the nearest category of the node that has ice,
///     or else new ice: Tsfc and the ice at Tf(sss) with the salinity ice_ref_salinity (mushy
///     enthalpy), snow at Tsfc
///   - a category with ice volume and no tracers (as above: a category an earlier repair
///     emptied, given area and volume again by a later increment, e.g. the outer-loop first
///     guess) gets tracers the same way
///   - a category with snow and a snow enthalpy above -rhos Lfresh / 2 (snow the increment gave
///     to a category that had none) gets the snow enthalpy at min(Tsfc, 0)
///   - a category thinner than Icepack's hi_min (an area increment over almost no ice: h of
///     1e-5 m makes linear_itd abort) gets the volume aicen hi_min, its snow and tracers kept
///   - a category whose thickness vicen / aicen is outside its range moves whole to the
///     neighbouring category (repeatedly), merged with it: areas and volumes added, Tsfc and the
///     area tracers area-weighted, ice enthalpy and salinity ice-volume-weighted, snow enthalpy
///     snow-volume-weighted (Icepack's rebin; its linear_itd aborts on unordered thicknesses)
/// Needs IcepackColumns::initParameters. Every node is repaired (halos included: the same
/// values give the same result).
RepairReport repairState(IceState &, double minArea, double sss = 34.0);

}  // namespace icemodel
