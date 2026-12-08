#pragma once

#include <chrono>
#include <map>
#include <string>
#include <vector>

#include "eckit/mpi/Comm.h"

namespace icemodel {

/// Wall-clock time per phase of the model step, accumulated over the run (this task).
class Timers {
 public:
  void add(const std::string & name, double seconds) {
    auto it = acc_.find(name);
    if (it == acc_.end()) {
      order_.push_back(name);
      acc_[name] = seconds;
    } else {
      it->second += seconds;
    }
  }
  /// Phases in first-use order with this task's time
  std::vector<std::pair<std::string, double>> list() const {
    std::vector<std::pair<std::string, double>> out;
    for (const auto & n : order_) out.emplace_back(n, acc_.at(n));
    return out;
  }
  /// Table of the phases: min, mean and max over the tasks of comm (collective). The phases must be
  /// the same on every task.
  std::string report(const eckit::mpi::Comm & comm) const;
  void reset() {
    acc_.clear();
    order_.clear();
  }

 private:
  std::map<std::string, double> acc_;
  std::vector<std::string> order_;
};

/// The timers of this process (the model's phases)
Timers & timers();

/// Adds the time of its scope to a phase
class ScopedTimer {
 public:
  ScopedTimer(Timers & t, const char * name)
      : t_(t), name_(name), start_(std::chrono::steady_clock::now()) {}
  ~ScopedTimer() {
    t_.add(name_, std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count());
  }

 private:
  Timers & t_;
  const char * name_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace icemodel
