#include "util/Namelist.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace icemodel {

namespace {
std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}
std::string trim(const std::string & s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  const auto b = s.find_last_not_of(" \t\r\n,");
  return s.substr(a, b - a + 1);
}
// Remove a trailing "! comment" outside quotes
std::string stripComment(const std::string & line) {
  char quote = 0;
  for (size_t k = 0; k < line.size(); ++k) {
    const char c = line[k];
    if (quote) {
      if (c == quote) quote = 0;
    } else if (c == '\'' || c == '"') {
      quote = c;
    } else if (c == '!') {
      return line.substr(0, k);
    }
  }
  return line;
}
}  // namespace

Namelist::Namelist(const std::string & path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Namelist: cannot open " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  parse(ss.str());
}

Namelist Namelist::fromString(const std::string & text) {
  Namelist nml;
  nml.parse(text);
  return nml;
}

void Namelist::parse(const std::string & text) {
  std::istringstream in(text);
  std::string line, group, key, value;
  auto flush = [&]() {
    if (!group.empty() && !key.empty()) {
      const std::string v = trim(value);
      groups_[group].emplace_back(key, v);
      all_[key] = v;
    }
    key.clear();
    value.clear();
  };
  while (std::getline(in, line)) {
    line = trim(stripComment(line));
    if (line.empty()) continue;
    if (line[0] == '&') {
      flush();
      group = lower(trim(line.substr(1)));
      groups_[group];
      continue;
    }
    if (line == "/" || line == "&end") {
      flush();
      group.clear();
      continue;
    }
    // key = value (a value may continue on the next lines: list continuation)
    char quote = 0;
    size_t eq = std::string::npos;
    for (size_t k = 0; k < line.size(); ++k) {
      const char c = line[k];
      if (quote) {
        if (c == quote) quote = 0;
      } else if (c == '\'' || c == '"') {
        quote = c;
      } else if (c == '=') {
        eq = k;
        break;
      }
    }
    if (eq != std::string::npos) {
      flush();
      key = lower(trim(line.substr(0, eq)));
      value = line.substr(eq + 1);
    } else {
      value += "," + line;
    }
    if (!line.empty() && line.back() == '/') {
      value = value.substr(0, value.rfind('/'));
      flush();
      group.clear();
    }
  }
  flush();
}

bool Namelist::has(const std::string & key) const { return all_.count(lower(key)) > 0; }

std::string Namelist::raw(const std::string & key) const {
  const auto it = all_.find(lower(key));
  if (it == all_.end()) throw std::runtime_error("Namelist: no key " + key);
  return it->second;
}

std::string Namelist::getString(const std::string & key, const std::string & def) const {
  if (!has(key)) return def;
  std::string v = trim(raw(key));
  if (v.size() >= 2 && (v.front() == '\'' || v.front() == '"')) {
    const char q = v.front();
    const auto e = v.find(q, 1);
    v = v.substr(1, e == std::string::npos ? std::string::npos : e - 1);
  }
  return v;
}

double Namelist::getDouble(const std::string & key, double def) const {
  if (!has(key)) return def;
  std::string v = lower(trim(raw(key)));
  std::replace(v.begin(), v.end(), 'd', 'e');
  return std::stod(v);
}

int Namelist::getInt(const std::string & key, int def) const {
  if (!has(key)) return def;
  return std::stoi(trim(raw(key)));
}

bool Namelist::getBool(const std::string & key, bool def) const {
  if (!has(key)) return def;
  const std::string v = lower(trim(raw(key)));
  if (v == ".true." || v == "t" || v == ".t." || v == "true") return true;
  if (v == ".false." || v == "f" || v == ".f." || v == "false") return false;
  throw std::runtime_error("Namelist: " + key + " is not a logical: " + v);
}

const std::vector<std::pair<std::string, std::string>> & Namelist::group(
    const std::string & g) const {
  static const std::vector<std::pair<std::string, std::string>> empty;
  const auto it = groups_.find(lower(g));
  return it == groups_.end() ? empty : it->second;
}

std::vector<std::string> Namelist::groups() const {
  std::vector<std::string> g;
  for (const auto & kv : groups_) g.push_back(kv.first);
  return g;
}

}  // namespace icemodel
