#pragma once

#include <memory>
#include <ostream>
#include <string>

#include "oops/base/Geometry.h"
#include "oops/base/Increment.h"
#include "oops/base/LinearModelBase.h"
#include "oops/base/ModelBase.h"
#include "oops/base/State.h"
#include "oops/interface/ModelAuxControl.h"
#include "oops/interface/ModelAuxIncrement.h"

#include "ijedi/Traits.h"

#include "IceModel.h"
#include "IceTlm.h"

namespace icemodel {

/// The ice model in oops' model factory of ijedi::Traits (YAML `model: {name: IceModel, ...}`).
///
/// i-JEDI's Traits fix the Model and LinearModel types (persistence and identity, see
/// docs/ijedi-wishlist.md, #7), but oops' ModelFactory and LinearModelFactory of those Traits
/// are open: an executable can add makers to them. These two classes are the makers' products;
/// registerIceModels() adds them. Nothing in i-JEDI is changed.
class IceModelOops : public oops::ModelBase<ijedi::Traits> {
  typedef oops::Geometry<ijedi::Traits> Geometry_;
  typedef oops::ModelAuxControl<ijedi::Traits> ModelAux_;
  typedef oops::State<ijedi::Traits> State_;

 public:
  static const std::string classname() { return "icemodel::IceModelOops"; }
  IceModelOops(const Geometry_ & geom, const eckit::Configuration & conf)
      : model_(geom.geometry(), conf) {}
  void initialize(State_ & xx) const override { model_.initialize(xx.state()); }
  void step(State_ & xx, const ModelAux_ & aux) const override {
    model_.step(xx.state(), aux.modelauxcontrol());
  }
  void finalize(State_ & xx) const override { model_.finalize(xx.state()); }
  const util::Duration & timeResolution() const override { return model_.timeResolution(); }

 private:
  void print(std::ostream & os) const override { os << model_; }
  IceModel model_;
};

/// The linear model (IceTlm) in oops' linear model factory of ijedi::Traits
/// (YAML `linear model: {name: IceTLM, model: ..., linear model: ..., window length: PT6H}`).
class IceTlmOops : public oops::LinearModelBase<ijedi::Traits> {
  typedef oops::Geometry<ijedi::Traits> Geometry_;
  typedef oops::Increment<ijedi::Traits> Increment_;
  typedef oops::ModelAuxControl<ijedi::Traits> ModelAuxCtl_;
  typedef oops::ModelAuxIncrement<ijedi::Traits> ModelAuxInc_;
  typedef oops::State<ijedi::Traits> State_;

 public:
  static const std::string classname() { return "icemodel::IceTlmOops"; }
  IceTlmOops(const Geometry_ & geom, const eckit::Configuration & conf)
      : tlm_(geom.geometry(), conf) {}
  void initializeTL(Increment_ & dx) const override { tlm_.initializeTL(dx.increment()); }
  void stepTL(Increment_ & dx, const ModelAuxInc_ & aux) const override {
    tlm_.stepTL(dx.increment(), aux.modelauxincrement());
  }
  void finalizeTL(Increment_ & dx) const override { tlm_.finalizeTL(dx.increment()); }
  void initializeAD(Increment_ & dx) const override { tlm_.initializeAD(dx.increment()); }
  void stepAD(Increment_ & dx, ModelAuxInc_ & aux) const override {
    tlm_.stepAD(dx.increment(), aux.modelauxincrement());
  }
  void finalizeAD(Increment_ & dx) const override { tlm_.finalizeAD(dx.increment()); }
  void setTrajectory(const State_ & xx, State_ & xlr, const ModelAuxCtl_ & aux) override {
    tlm_.setTrajectory(xx.state(), xlr.state(), aux.modelauxcontrol());
  }
  const util::Duration & timeResolution() const override { return tlm_.timeResolution(); }
  const util::Duration & stepTrajectory() const override { return tlm_.stepTrajectory(); }

 private:
  void print(std::ostream & os) const override { os << tlm_; }
  IceTlm tlm_;
};

/// Adds "IceModel" to oops' model factory and "IceTLM" to its linear model factory (ijedi::Traits)
void registerIceModels();

}  // namespace icemodel
