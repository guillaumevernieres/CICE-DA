// Core unit tests without MPI: namelist parsing (CICE ice_in syntax) and calendar.
#include <cmath>
#include <iostream>
#include <string>

#include "util/Calendar.h"
#include "util/Namelist.h"

namespace {
int failures = 0;
void check(bool ok, const std::string & what) {
  if (!ok) {
    std::cerr << "FAILED: " << what << std::endl;
    ++failures;
  }
}
}  // namespace

int main(int argc, char ** argv) {
  using namespace icemodel;

  const std::string text = R"(
&setup_nml
    dt                  = 300
    histfreq            = 'm','d','h','1','x'
    latpnt(1)           =  90.
    runtype             = 'continue'   ! a comment
/
&grid_nml
    grid_ice     = 'B'
    ncat         = 5
/
&dynamics_nml
    kdyn            = 1
    dyn_area_min    = 0.001d0
    revised_evp     = .false.
    Cf              = 17.
/
)";
  const Namelist nml = Namelist::fromString(text);
  check(nml.getInt("dt", 0) == 300, "integer");
  check(nml.getString("grid_ice", "") == "B", "string");
  check(nml.getString("runtype", "") == "continue", "string with comment");
  check(std::abs(nml.getDouble("dyn_area_min", 0.0) - 0.001) < 1e-15, "d exponent");
  check(nml.getBool("revised_evp", true) == false, "logical");
  check(std::abs(nml.getDouble("cf", 0.0) - 17.0) < 1e-15, "mixed case key");
  check(nml.group("grid_nml").size() == 2, "group size");
  check(!nml.has("nilyr"), "absent key");

  // a real ice_in, when given
  if (argc > 1) {
    const Namelist gfs(argv[1]);
    check(gfs.getString("grid_ice", "") == "B", "GFS ice_in grid_ice");
    check(gfs.getInt("ktherm", 0) == 2, "GFS ice_in ktherm");
    check(gfs.getString("shortwave", "") == "dEdd", "GFS ice_in shortwave");
  }

  // calendar
  const Time t = parseIso("2026-05-03T18:00:00Z");
  check(toIso(t) == "2026-05-03T18:00:00Z", "ISO round trip");
  check(dayOfYear(t) == 123.0, "day of year");
  check(secondsOfDay(t) == 64800.0, "seconds of day");
  check(formatTime("iced.%Y-%m-%d-%s.nc", t) == "iced.2026-05-03-64800.nc", "file pattern");
  check(dayOfYear(parseIso("2024-12-31T00:00:00Z")) == 366.0, "leap year");
  check(parseIso("2026-01-01T00:00:00Z") - parseIso("2025-12-31T21:00:00Z") == 10800, "difference");

  std::cout << (failures == 0 ? "PASSED" : "FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}
