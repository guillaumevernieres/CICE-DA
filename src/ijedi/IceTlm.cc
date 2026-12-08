#include "IceTlm.h"

#include <cmath>

#include "atlas/array.h"
#include "eckit/exception/Exceptions.h"
#include "mist/base/ModelAuxControl.h"
#include "oops/util/Logger.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Increment/Increment.h"
#include "ijedi/State/State.h"

#include "util/Calendar.h"
#include "grid/IceSubgrid.h"

namespace icemodel {

namespace {
void copyFields(const atlas::FieldSet & from, atlas::FieldSet & to,
                const std::vector<std::string> & names) {
  for (const std::string & name : names) {
    const auto s = atlas::array::make_view<const double, 2>(from.field(name));
    auto d = atlas::array::make_view<double, 2>(to.field(name));
    for (idx_t n = 0; n < s.shape(0); ++n) {
      for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
    }
  }
}
}  // namespace

IceTlm::IceTlm(const ijedi::Geometry & geom, const eckit::Configuration & conf)
    : geom_(geom), conf_(conf), window_(conf.getString("window length", "PT6H")) {
  model_ = std::make_unique<IceModel>(geom_, conf_.getSubConfiguration("model"));
  tstep_ = model_->timeResolution();
}

IceTlm::~IceTlm() = default;

void IceTlm::setTrajectory(const ijedi::State & xx, ijedi::State & xlr,
                           const mist::ModelAuxControl &) {
  // the trajectory state at the linear model's resolution (the same geometry): a copy
  for (const auto & f : xx.fieldSet()) {
    if (!xlr.fieldSet().has(f.name())) continue;
    const auto s = atlas::array::make_view<const double, 2>(f);
    auto d = atlas::array::make_view<double, 2>(xlr.fieldSet().field(f.name()));
    for (idx_t n = 0; n < s.shape(0); ++n) {
      for (idx_t l = 0; l < s.shape(1); ++l) d(n, l) = s(n, l);
    }
  }
  if (nsteps_ > 0) return;
  ijedi::State x0(xx);
  model_->initialize(x0);
  mapper_ = std::make_unique<StateMapper>(model_->config().dims);
  if (model_->displacementEnabled()) {
    // the displacement at the start of the first step, as in the nonlinear model
    displacement_ = std::make_unique<UpwindTL::Displacement>(model_->displace(x0, false));
  }
  t0_ = xx.validTime();
  nsteps_ = static_cast<int>(std::lround(window_.toSeconds() / tstep_.toSeconds()));
  const eckit::LocalConfiguration lmc = conf_.getSubConfiguration("linear model");
  const std::string steps = lmc.getString("steps", "model");
  if (steps != "model" && steps != "identity") {
    throw eckit::UserError("IceTlm: linear model.steps is model or identity", Here());
  }
  if (steps == "identity") {
    oops::Log::info() << "IceTlm: identity steps (" << nsteps_ << ") from " << t0_
                      << (displacement_ ? ", with the TL of the displacement at step 0" : "")
                      << std::endl;
    return;
  }
  lm_ = std::make_unique<IceLinearModel>(*model_, LinearModelConfig::fromConfig(lmc));
  oops::Log::info() << "IceTlm: trajectory of " << nsteps_ << " steps from " << t0_ << std::endl;
  lm_->setTrajectory(parseIso(t0_.toString()), nsteps_);
}

void IceTlm::apply(ijedi::Increment & dx, int k, bool adjoint) const {
  if (nsteps_ == 0) throw eckit::UserError("IceTlm: step before setTrajectory", Here());
  if (k < 0 || k >= nsteps_) {
    throw eckit::UserError("IceTlm: step " + std::to_string(k) + " outside the trajectory", Here());
  }
  const IceDims & dims = model_->config().dims;
  IceState full(model_->mesh(), dims);
  const std::vector<std::string> names = mapper_->iceFieldNames();
  // the hidden variables, then the increment's (a permutation: the same code for the adjoint)
  if (hidden_) copyFields(hidden_->fields(), full.fields(), names);
  mapper_->toIce(dx.fieldSet(), full, true);
  if (k == 0 && displacement_ && !adjoint) displacementTL(dx, full, false);
  if (!lm_) {
    // identity steps
  } else if (model_->subgrid() != nullptr) {
    IceState sub(lm_->mesh(), dims);
    model_->subgrid()->toSub().execute(full.fields(), sub.fields(), names);
    if (adjoint) {
      lm_->stepAD(k, sub);
    } else {
      lm_->stepTL(k, sub);
    }
    model_->subgrid()->toFull().execute(sub.fields(), full.fields(), names);
  } else if (adjoint) {
    lm_->stepAD(k, full);
  } else {
    lm_->stepTL(k, full);
  }
  if (k == 0 && displacement_ && adjoint) displacementTL(dx, full, true);
  mapper_->fromIce(full, dx.fieldSet());
  bool complete = true;
  for (const std::string & v : mapper_->variableNames()) complete = complete && dx.fieldSet().has(v);
  if (!complete) {
    if (!hidden_) hidden_ = std::make_unique<IceState>(model_->mesh(), dims);
    copyFields(full.fields(), hidden_->fields(), names);
  }
}

void IceTlm::displacementTL(ijedi::Increment & dx, IceState & full, bool adjoint) const {
  const UpwindTL & w = model_->displacer();
  const IceMesh & mesh = model_->mesh();
  const std::vector<std::string> & dn = IceModel::displacementVariables();
  atlas::FieldSet & fs = dx.fieldSet();
  const bool has = fs.has(dn[0]) && fs.has(dn[1]);
  atlas::Field du = mesh.createField("du", 1), dv = mesh.createField("dv", 1);
  IceState out(mesh, model_->config().dims);
  if (!adjoint) {
    if (has) {
      model_->displacementMap().toU(fs.field(dn[0]), fs.field(dn[1]), du, dv);
    } else {
      atlas::array::make_view<double, 2>(du).assign(0.0);
      atlas::array::make_view<double, 2>(dv).assign(0.0);
    }
    w.displacementTL(*displacement_, full, du, dv, out);
    // the displacement is consumed
    if (has) {
      for (const auto & name : dn) atlas::array::make_view<double, 2>(fs.field(name)).assign(0.0);
    }
  } else {
    w.displacementAD(*displacement_, full, out, du, dv);
    if (has) model_->displacementMap().toUAD(du, dv, fs.field(dn[0]), fs.field(dn[1]));
  }
  // the transported fields of the result (owned nodes); the others are the increment's
  for (const std::string & name : w.fields()) {
    const auto src = atlas::array::make_view<const double, 2>(out.field(name));
    auto dst = atlas::array::make_view<double, 2>(full.field(name));
    for (const idx_t n : mesh.ownedNodes()) {
      for (idx_t l = 0; l < src.shape(1); ++l) dst(n, l) = src(n, l);
    }
  }
}

void IceTlm::stepTL(ijedi::Increment & dx, const mist::ModelAuxIncrement &) const {
  const int k = static_cast<int>(std::lround((dx.validTime() - t0_).toSeconds() / tstep_.toSeconds()));
  apply(dx, k, false);
  dx.updateTime(tstep_);
}

void IceTlm::stepAD(ijedi::Increment & dx, mist::ModelAuxIncrement &) const {
  const int k =
      static_cast<int>(std::lround((dx.validTime() - t0_).toSeconds() / tstep_.toSeconds())) - 1;
  apply(dx, k, true);
  dx.updateTime(-tstep_);
}

void IceTlm::print(std::ostream & os) const {
  os << "icemodel::IceTlm: window " << window_ << ", step " << tstep_;
  if (lm_) os << ", trajectory from " << t0_;
}

}  // namespace icemodel
