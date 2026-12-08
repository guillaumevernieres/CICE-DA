#pragma once

#include <map>
#include <string>
#include <vector>

namespace icemodel {

/// A Fortran namelist file (CICE's ice_in), parsed into group -> key -> value strings.
/// Keys are lower case; values keep their namelist spelling (quotes, .true., 1.d-3, lists).
class Namelist {
 public:
  Namelist() = default;
  explicit Namelist(const std::string & path);
  static Namelist fromString(const std::string & text);

  bool has(const std::string & key) const;
  /// Value of key in any group (keys are unique across the CICE groups)
  std::string raw(const std::string & key) const;
  std::string getString(const std::string & key, const std::string & def) const;
  double getDouble(const std::string & key, double def) const;
  int getInt(const std::string & key, int def) const;
  bool getBool(const std::string & key, bool def) const;

  /// All (key, value) pairs of a group, in file order
  const std::vector<std::pair<std::string, std::string>> & group(const std::string & g) const;
  std::vector<std::string> groups() const;

 private:
  void parse(const std::string & text);
  std::map<std::string, std::vector<std::pair<std::string, std::string>>> groups_;
  std::map<std::string, std::string> all_;
};

}  // namespace icemodel
