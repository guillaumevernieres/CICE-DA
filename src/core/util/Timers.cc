#include "util/Timers.h"

#include <cstdio>
#include <sstream>

namespace icemodel {

Timers & timers() {
  static Timers t;
  return t;
}

std::string Timers::report(const eckit::mpi::Comm & comm) const {
  const auto phases = list();
  std::vector<double> sum(phases.size()), mx(phases.size()), mn(phases.size());
  for (size_t k = 0; k < phases.size(); ++k) sum[k] = mx[k] = mn[k] = phases[k].second;
  comm.allReduceInPlace(sum.begin(), sum.end(), eckit::mpi::sum());
  comm.allReduceInPlace(mx.begin(), mx.end(), eckit::mpi::max());
  comm.allReduceInPlace(mn.begin(), mn.end(), eckit::mpi::min());
  std::ostringstream os;
  char line[160];
  std::snprintf(line, sizeof(line), "%-28s %10s %10s %10s\n", "phase", "min (s)", "mean (s)",
                "max (s)");
  os << line;
  for (size_t k = 0; k < phases.size(); ++k) {
    std::snprintf(line, sizeof(line), "%-28s %10.2f %10.2f %10.2f\n", phases[k].first.c_str(),
                  mn[k], sum[k] / comm.size(), mx[k]);
    os << line;
  }
  return os.str();
}

}  // namespace icemodel
