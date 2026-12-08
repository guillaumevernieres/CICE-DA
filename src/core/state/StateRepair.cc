#include "state/StateRepair.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

#include "atlas/array.h"
#include "eckit/mpi/Comm.h"

#include "column/IcepackColumns.h"

namespace icemodel {

void RepairReport::allReduce(const eckit::mpi::Comm & comm) {
  for (long * v : {&negative, &overfull, &emptied, &noVolume, &newTracers, &noTracers, &snowNoEnthalpy, &thin, &rebinned}) {
    comm.allReduceInPlace(*v, eckit::mpi::sum());
  }
}

std::string RepairReport::str() const {
  std::ostringstream os;
  os << negative << " negative values set to 0, " << overfull << " cells with total area > 1 "
     << "scaled, " << emptied << " categories emptied, " << noVolume
     << " categories with area and no volume given volume (" << newTracers
     << " of them given tracers), " << noTracers
     << " categories with ice and no tracers given tracers, " << snowNoEnthalpy
     << " categories with snow and no snow enthalpy given it, " << thin
     << " categories raised to the minimum thickness, " << rebinned
     << " categories moved to the category of their thickness";
  return os.str();
}

RepairReport repairState(IceState & s, double minArea, double sss) {
  RepairReport r;
  const IceDims & d = s.dims();
  const int ncat = d.ncat, nilyr = d.nilyr, nslyr = d.nslyr;
  auto a = atlas::array::make_view<double, 2>(s.field("aicen"));
  auto v = atlas::array::make_view<double, 2>(s.field("vicen"));
  auto vs = atlas::array::make_view<double, 2>(s.field("vsnon"));
  auto tsfc = atlas::array::make_view<double, 2>(s.field("Tsfcn"));
  auto qi = atlas::array::make_view<double, 2>(s.field("qice"));
  auto si = atlas::array::make_view<double, 2>(s.field("sice"));
  auto qs = atlas::array::make_view<double, 2>(s.field("qsno"));
  std::vector<atlas::array::ArrayView<double, 2>> zeroed;
  for (const char * name : {"apnd", "hpnd", "ipnd", "iage", "alvl", "vlvl", "dhs", "ffrac"}) {
    zeroed.push_back(atlas::array::make_view<double, 2>(s.field(name)));
  }

  const std::vector<double> bounds = IcepackColumns::categoryBounds();
  std::vector<double> hmid(ncat);
  for (int k = 0; k < ncat; ++k) {
    const double top = k + 1 < ncat ? bounds[k + 1] : bounds[k] + 1.0;
    hmid[k] = 0.5 * (bounds[k] + top);
  }
  const double tf = IcepackColumns::freezingTemperature(sss);
  const double sref = IcepackColumns::constant("ice_ref_salinity");
  const double qnew = IcepackColumns::mushyEnthalpy(tf, sref);
  const double rhos = IcepackColumns::constant("rhos");
  const double lfresh = IcepackColumns::constant("Lfresh");
  const double cpIce = IcepackColumns::constant("cp_ice");
  const double himin = IcepackColumns::constant("hi_min");
  // below these, an enthalpy is that of real ice / snow (snow: -rhos (Lfresh - cp_ice T) is
  // below -rhos Lfresh at any T <= 0)
  const double qMinIce = -1.0e6;
  const double qMinSnow = -0.5 * rhos * lfresh;

  for (idx_t n = 0; n < a.shape(0); ++n) {
    double total = 0.0;
    for (int k = 0; k < ncat; ++k) {
      for (double * x : {&a(n, k), &v(n, k), &vs(n, k)}) {
        if (*x < 0.0) {
          *x = 0.0;
          ++r.negative;
        }
      }
      total += a(n, k);
    }
    if (total > 1.0 + 1.0e-12) {
      ++r.overfull;
      for (int k = 0; k < ncat; ++k) a(n, k) /= total;
    }
    // ice tracers: an enthalpy of real ice (below -1e6 J/m^3, a liquid fraction under ~0.5%);
    // an empty category's 0, plus an increment's round-off, is none
    auto hasTracers = [&](int k) {
      for (int l = 0; l < nilyr; ++l) if (qi(n, k * nilyr + l) < qMinIce) return true;
      return false;
    };
    for (int k = 0; k < ncat; ++k) {
      if (a(n, k) < minArea) {
        if (a(n, k) > 0.0 || v(n, k) > 0.0 || vs(n, k) > 0.0) ++r.emptied;
        a(n, k) = v(n, k) = vs(n, k) = 0.0;
        for (auto & z : zeroed) z(n, k) = 0.0;
        for (int l = 0; l < nilyr; ++l) qi(n, k * nilyr + l) = si(n, k * nilyr + l) = 0.0;
        for (int l = 0; l < nslyr; ++l) qs(n, k * nslyr + l) = 0.0;
        continue;
      }
      if (v(n, k) > 0.0) {
        if (v(n, k) < a(n, k) * himin) {
          v(n, k) = a(n, k) * himin;
          ++r.thin;
        }
        if (hasTracers(k)) continue;
        ++r.noTracers;
      } else {
        ++r.noVolume;
        v(n, k) = a(n, k) * hmid[k];
        vs(n, k) = 0.0;
        if (hasTracers(k)) continue;
        ++r.newTracers;
      }
      // the nearest category with ice and tracers
      int src = -1;
      for (int dk = 1; dk < ncat && src < 0; ++dk) {
        for (int kk : {k - dk, k + dk}) {
          if (src < 0 && kk >= 0 && kk < ncat && kk != k && v(n, kk) > 0.0 && hasTracers(kk)) {
            src = kk;
          }
        }
      }
      if (src >= 0) {
        tsfc(n, k) = tsfc(n, src);
        for (int l = 0; l < nilyr; ++l) {
          qi(n, k * nilyr + l) = qi(n, src * nilyr + l);
          si(n, k * nilyr + l) = si(n, src * nilyr + l);
        }
        for (int l = 0; l < nslyr; ++l) qs(n, k * nslyr + l) = qs(n, src * nslyr + l);
      } else {
        tsfc(n, k) = tf;
        for (int l = 0; l < nilyr; ++l) {
          qi(n, k * nilyr + l) = qnew;
          si(n, k * nilyr + l) = sref;
        }
        for (int l = 0; l < nslyr; ++l) {
          qs(n, k * nslyr + l) = -rhos * (lfresh - cpIce * std::min(tf, 0.0));
        }
      }
    }
    // snow without snow enthalpy (a category with no snow given snow by the increment, e.g. the
    // balance's snow with the area): snow at min(Tsfc, 0) (Icepack aborts on snow near 0 J/m^3,
    // i.e. above melting)
    for (int k = 0; k < ncat; ++k) {
      if (a(n, k) <= 0.0 || vs(n, k) <= 0.0) continue;
      bool cold = false;
      for (int l = 0; l < nslyr; ++l) cold = cold || qs(n, k * nslyr + l) < qMinSnow;
      if (cold) continue;
      ++r.snowNoEnthalpy;
      for (int l = 0; l < nslyr; ++l) {
        qs(n, k * nslyr + l) = -rhos * (lfresh - cpIce * std::min(tsfc(n, k), 0.0));
      }
    }
    // categories whose thickness left their range: the whole category moves to the category of
    // its thickness (as Icepack's rebin), merged with what is there
    for (int pass = 0; pass < ncat; ++pass) {
      bool moved = false;
      for (int k = 0; k < ncat; ++k) {
        if (a(n, k) <= 0.0) continue;
        const double h = v(n, k) / a(n, k);
        int to = k;
        if (k + 1 < ncat && h > bounds[k + 1]) to = k + 1;
        if (k > 0 && h < bounds[k]) to = k - 1;
        if (to == k) continue;
        moved = true;
        ++r.rebinned;
        const double a1 = a(n, k), a2 = a(n, to), v1 = v(n, k), v2 = v(n, to);
        const double s1 = vs(n, k), s2 = vs(n, to);
        auto mix = [](double x1, double w1, double x2, double w2) {
          return w1 + w2 > 0.0 ? (x1 * w1 + x2 * w2) / (w1 + w2) : 0.0;
        };
        tsfc(n, to) = mix(tsfc(n, k), a1, tsfc(n, to), a2);
        for (auto & z : zeroed) z(n, to) = mix(z(n, k), a1, z(n, to), a2);
        for (int l = 0; l < nilyr; ++l) {
          qi(n, to * nilyr + l) = mix(qi(n, k * nilyr + l), v1, qi(n, to * nilyr + l), v2);
          si(n, to * nilyr + l) = mix(si(n, k * nilyr + l), v1, si(n, to * nilyr + l), v2);
        }
        for (int l = 0; l < nslyr; ++l) {
          qs(n, to * nslyr + l) = s1 + s2 > 0.0
                                      ? mix(qs(n, k * nslyr + l), s1, qs(n, to * nslyr + l), s2)
                                      : qs(n, k * nslyr + l);
        }
        a(n, to) = a1 + a2;
        v(n, to) = v1 + v2;
        vs(n, to) = s1 + s2;
        a(n, k) = v(n, k) = vs(n, k) = 0.0;
        for (auto & z : zeroed) z(n, k) = 0.0;
        for (int l = 0; l < nilyr; ++l) qi(n, k * nilyr + l) = si(n, k * nilyr + l) = 0.0;
        for (int l = 0; l < nslyr; ++l) qs(n, k * nslyr + l) = 0.0;
      }
      if (!moved) break;
    }
  }
  return r;
}

}  // namespace icemodel
