#pragma once

#include <cstdint>
#include <string>

namespace icemodel {

/// Times are seconds since 1970-01-01T00:00:00Z, proleptic Gregorian calendar (CICE with
/// use_leap_years = .true.).
using Time = std::int64_t;

struct CivilTime {
  int year = 1970;
  int month = 1;
  int day = 1;
  int seconds = 0;  // into the day
};

Time toTime(const CivilTime &);
CivilTime toCivil(Time);
/// ISO 8601 "YYYY-MM-DDThh:mm:ssZ"
Time parseIso(const std::string &);
std::string toIso(Time);
/// Day of the year, 1-based (Icepack's yday) and seconds into the day (Icepack's sec)
double dayOfYear(Time);
double secondsOfDay(Time);
/// Expand %Y %m %d %H %M %S %s (seconds of the day, 5 digits, as in CICE file names)
std::string formatTime(const std::string & pattern, Time);

}  // namespace icemodel
