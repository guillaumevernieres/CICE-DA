#pragma once

#include <ostream>
#include <string>

#include "grid/IceMesh.h"
#include "state/IceState.h"

namespace icemodel {

/// Global budgets and extremes of the state over the owned wet nodes.
/// The sums are reduced over the tasks, so their last bits depend on the decomposition (the
/// order of the additions); the state itself does not.
struct Budget {
  double area = 0.0;        // ice area (m^2)
  double iceVolume = 0.0;   // m^3
  double snowVolume = 0.0;  // m^3
  double iceMass = 0.0;     // kg
  double snowMass = 0.0;    // kg
  double salt = 0.0;        // kg of salt in the ice
  double enthalpy = 0.0;    // J (ice and snow)
  double minAicen = 0.0, minVicen = 0.0, minVsnon = 0.0;
  double maxAice = 0.0;     // largest total concentration
  double maxSpeed = 0.0;    // m/s
  std::string str() const;
};

Budget computeBudget(const IceState &, double rhoi, double rhos);

}  // namespace icemodel
