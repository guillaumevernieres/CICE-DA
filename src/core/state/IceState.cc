#include "state/IceState.h"

namespace icemodel {

const std::vector<std::string> & IceState::categoryFields() {
  static const std::vector<std::string> names = {"aicen", "vicen", "vsnon", "Tsfcn", "iage",
                                                 "alvl",  "vlvl",  "apnd",  "hpnd",  "ipnd",
                                                 "dhs",   "ffrac"};
  return names;
}

const std::vector<std::string> & IceState::stressFields() {
  static const std::vector<std::string> names = {"stressp", "stressm", "stress12"};
  return names;
}

const std::vector<std::string> & IceState::restartExtras() {
  static const std::vector<std::string> names = {"scale_factor", "coszen", "swvdr", "swvdf",
                                                 "swidr", "swidf", "strocnxT", "strocnyT",
                                                 "fsnow"};
  return names;
}

IceState::IceState(const IceMesh & mesh, const IceDims & dims) : mesh_(mesh), dims_(dims) {
  for (const auto & name : categoryFields()) fields_.add(mesh_.createField(name, dims_.ncat));
  fields_.add(mesh_.createField("qice", dims_.ncat * dims_.nilyr));
  fields_.add(mesh_.createField("sice", dims_.ncat * dims_.nilyr));
  fields_.add(mesh_.createField("qsno", dims_.ncat * dims_.nslyr));
  fields_.add(mesh_.createField("uvel", 1));
  fields_.add(mesh_.createField("vvel", 1));
  fields_.add(mesh_.createField("iceumask", 1));
  for (const auto & name : stressFields()) fields_.add(mesh_.createField(name, 4));
  for (const auto & name : restartExtras()) fields_.add(mesh_.createField(name, 1));
}

void IceState::haloExchange() { mesh_.haloExchange(fields_); }

void IceState::fillFoldTwins() {
  mesh_.fillFoldTwins(fields_.field("uvel"));
  mesh_.fillFoldTwins(fields_.field("vvel"));
  mesh_.fillFoldTwins(fields_.field("iceumask"), false);
}

}  // namespace icemodel
