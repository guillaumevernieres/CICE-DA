#include "util/Calendar.h"

#include <cstdio>
#include <stdexcept>

namespace icemodel {

namespace {
// Days from 1970-01-01 of a civil date, and back (H. Hinnant's algorithms)
std::int64_t daysFromCivil(int y, unsigned m, unsigned d) {
  y -= m <= 2;
  const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
  const unsigned yoe = static_cast<unsigned>(y - era * 400);
  const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + static_cast<std::int64_t>(doe) - 719468;
}
void civilFromDays(std::int64_t z, int & y, int & m, int & d) {
  z += 719468;
  const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const unsigned doe = static_cast<unsigned>(z - era * 146097);
  const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  d = static_cast<int>(doy - (153 * mp + 2) / 5 + 1);
  m = static_cast<int>(mp < 10 ? mp + 3 : mp - 9);
  y = static_cast<int>(yoe) + static_cast<int>(era * 400) + (m <= 2);
}
std::int64_t floorDiv(std::int64_t a, std::int64_t b) {
  return a / b - ((a % b != 0) && ((a < 0) != (b < 0)));
}
}  // namespace

Time toTime(const CivilTime & c) {
  return daysFromCivil(c.year, c.month, c.day) * 86400 + c.seconds;
}

CivilTime toCivil(Time t) {
  CivilTime c;
  const std::int64_t days = floorDiv(t, 86400);
  c.seconds = static_cast<int>(t - days * 86400);
  civilFromDays(days, c.year, c.month, c.day);
  return c;
}

Time parseIso(const std::string & s) {
  int y, mo, d, h = 0, mi = 0, se = 0;
  if (std::sscanf(s.c_str(), "%d-%d-%dT%d:%d:%d", &y, &mo, &d, &h, &mi, &se) < 3) {
    throw std::runtime_error("parseIso: bad date " + s);
  }
  return toTime({y, mo, d, h * 3600 + mi * 60 + se});
}

std::string toIso(Time t) {
  const CivilTime c = toCivil(t);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", c.year, c.month, c.day,
                c.seconds / 3600, (c.seconds / 60) % 60, c.seconds % 60);
  return buf;
}

double dayOfYear(Time t) {
  const CivilTime c = toCivil(t);
  return static_cast<double>(daysFromCivil(c.year, c.month, c.day) - daysFromCivil(c.year, 1, 1)
                             + 1);
}

double secondsOfDay(Time t) { return static_cast<double>(toCivil(t).seconds); }

std::string formatTime(const std::string & pattern, Time t) {
  const CivilTime c = toCivil(t);
  std::string out;
  char buf[16];
  for (size_t k = 0; k < pattern.size(); ++k) {
    if (pattern[k] != '%' || k + 1 == pattern.size()) {
      out += pattern[k];
      continue;
    }
    const char f = pattern[++k];
    switch (f) {
      case 'Y': std::snprintf(buf, sizeof(buf), "%04d", c.year); break;
      case 'm': std::snprintf(buf, sizeof(buf), "%02d", c.month); break;
      case 'd': std::snprintf(buf, sizeof(buf), "%02d", c.day); break;
      case 'H': std::snprintf(buf, sizeof(buf), "%02d", c.seconds / 3600); break;
      case 'M': std::snprintf(buf, sizeof(buf), "%02d", (c.seconds / 60) % 60); break;
      case 'S': std::snprintf(buf, sizeof(buf), "%02d", c.seconds % 60); break;
      case 's': std::snprintf(buf, sizeof(buf), "%05d", c.seconds); break;
      case '%': std::snprintf(buf, sizeof(buf), "%%"); break;
      default: std::snprintf(buf, sizeof(buf), "%%%c", f);
    }
    out += buf;
  }
  return out;
}

}  // namespace icemodel
