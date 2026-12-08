#pragma once

#include <string>
#include <vector>

#include "atlas/field.h"

#include "transport/Upwind.h"

namespace icemodel {

/// Tangent linear and adjoint of the upwind transport (Upwind::step) with frozen velocities
/// (TL plan, phase 3).
///
/// With the velocities fixed, the face coefficients, the upwind cells and the number of
/// substeps are fixed, and each substep is linear in the conserved quantities Q. What is left
/// of the nonlinearity is the conversion between the state and Q (products of a base with
/// tracers, and the division back). So one call is A = F' U_n ... U_1 C', where:
///   - C' linearizes toConserved at the trajectory state before the call: dQ_t = dtr w + tr dw,
///     with w the base times the strata tracers, by the product rule;
///   - U_s is one upwind substep, dQ_n += -sum_f w_f dQ(up_f), after a halo exchange of dQ. The
///     nonlinear model skips an empty upwind category, which is a no-op on Q = 0, so the TL
///     carries dQ there too;
///   - F' linearizes fromConserved at the trajectory state after the call. The clip of the base
///     quantities at 0 has derivative 1 (keeping the state valid is the outer loop's job). A
///     tracer of a category the TL treats as empty gets 0, except Tsfcn, which keeps its
///     increment. The nonlinear model's threshold is w > puny^2, but the exact derivative
///     dtr = (dQ - tr dw) / w of a trace of ice (the upwind scheme leaks traces of 1e-22 into
///     empty neighbours, and categories of 1e-6 are common) is huge: an inflow from a full
///     neighbour changes the trace's tracer completely. So the TL treats a category as empty
///     where its trajectory area is below emptyArea() (default 1e-4), and a tracer where its
///     weight w (its base times its strata) is below emptyWeight() (default 1e-8).
/// Land cells keep their increment. The adjoint runs the transposes in reverse. The halo
/// contributions of U_s' go back to their owners through IceMesh::adjointHaloExchange.
///
/// The increments are IceStates: their transported fields (aicen, vicen, vsnon and every
/// tracer field, fields()) are read on the owned nodes and written on the owned nodes; the other
/// fields are not touched.
class UpwindTL : public Upwind {
 public:
  using Upwind::Upwind;

  /// The trajectory of one call: the transported fields before and after it (owned and halo
  /// nodes), the face coefficients and the substeps
  struct Trajectory {
    Faces faces;
    int nsub = 0;
    double dts = 0.0;
    atlas::FieldSet before, after;
  };
  /// Run the nonlinear step on x (velocities set, halo up to date) and keep its trajectory;
  /// x is transported in place, as Upwind::step does
  Trajectory linearize(IceState & x, double dt) const;

  /// dy = A dx (dx and dy must be different states)
  void tl(const Trajectory &, const IceState & dx, IceState & dy) const;
  /// dx = A' dy (dx and dy must be different states)
  void ad(const Trajectory &, const IceState & dy, IceState & dx) const;

  /// The transported fields: aicen, vicen, vsnon and the tracers' fields
  std::vector<std::string> fields() const;

  /// The trajectory of a displacement (Upwind::displace, a pseudo-time of 1 s): the transported
  /// fields before and after it, the face coefficients of the displacement, the substeps and the
  /// conserved quantities at the start of every substep (halo up to date)
  struct Displacement {
    Faces faces;
    int nsub = 1;
    double dts = 1.0;
    atlas::FieldSet before, after;
    std::vector<atlas::Field> q;
  };
  /// Displace x by (du, dv) metres at the U points (Upwind::displace; halos up to date) and keep
  /// the trajectory. With d = 0 the state is unchanged and the trajectory has one substep.
  Displacement linearizeDisplacement(IceState & x, const atlas::Field & du,
                                     const atlas::Field & dv) const;
  /// dy = W_x dx + W_d (ddu, ddv), the TL of the displacement with respect to the state and to the
  /// displacement (dx and dy must be different states; ddu, ddv on the owned U points).
  /// The upwind cells are those of the trajectory; on a face the trajectory does not cross (zero
  /// coefficient, e.g. every face for d = 0) the flux of the increment carries the mean of the
  /// two cells, so that the TL at d = 0 is the centred -div(Q dd), the mean of the two one-sided
  /// derivatives.
  void displacementTL(const Displacement &, const IceState & dx, const atlas::Field & ddu,
                      const atlas::Field & ddv, IceState & dy) const;
  /// Its adjoint: dx = W_x' dy, and (ddu, ddv) = W_d' dy on the owned U points (overwritten; the
  /// halo is zero)
  void displacementAD(const Displacement &, const IceState & dy, IceState & dx,
                      atlas::Field & ddu, atlas::Field & ddv) const;

  void setEmptyThresholds(double area, double weight) {
    emptyArea_ = area;
    emptyWeight_ = weight;
  }
  double emptyArea() const { return emptyArea_; }
  double emptyWeight() const { return emptyWeight_; }

 private:
  double emptyArea_ = 1.0e-4, emptyWeight_ = 1.0e-8;
  /// A copy of the transported fields of x (owned and halo nodes)
  atlas::FieldSet keep(const IceState & x) const;
  /// The flux of the displacement increment over the substep sub of the trajectory:
  /// dq -= sgn dts / area dcf Q(face), with Q(face) the trajectory's upwind (or centred) value
  void displacementFluxTL(const Displacement &, int sub, const Faces & dfc,
                          atlas::Field & dq) const;
  /// Its adjoint with respect to the face coefficients: cfbar += (d dq / d dcf)' dq
  void displacementFluxAD(const Displacement &, int sub, const atlas::Field & dq,
                          std::vector<std::array<double, 4>> & cfbar) const;
  /// Linearized toConserved at the state x: dQ (owned nodes) from dx
  void toConservedTL(const atlas::FieldSet & x, const IceState & dx, atlas::Field & dq) const;
  /// Its adjoint: dx += C' dq (the transported fields of dx on the owned nodes)
  void toConservedAD(const atlas::FieldSet & x, const atlas::Field & dq, IceState & dx) const;
  /// Linearized fromConserved at the state x (after the call); din is the call's input
  /// increment (for Tsfcn of an empty category)
  void fromConservedTL(const atlas::FieldSet & x, const atlas::Field & dq, const IceState & din,
                       IceState & dy) const;
  /// Its adjoint: dq = F' dy, and din += the passed-through part
  void fromConservedAD(const atlas::FieldSet & x, const IceState & dy, atlas::Field & dq,
                       IceState & din) const;
  /// One upwind substep and its adjoint, on dq (the adjoint accumulates into the halo)
  void substepTL(const Faces &, double dts, atlas::Field & dq) const;
  void substepAD(const Faces &, double dts, atlas::Field & dq) const;
};

}  // namespace icemodel
