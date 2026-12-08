!> Forward-mode linearization by hand-mirrored code: a value and its derivatives in nd directions.
!>
!> The column physics TL of the vertical thermodynamics (icepack_tl_thermo.F90) is Icepack's code
!> rewritten on this type: every operation carries the derivatives of its result with the chain
!> rule, and every switch (max, min, if on a comparison) follows the value, i.e. the trajectory's
!> branch. nd = 1 is the TL in one direction; nd = the column's size gives its Jacobian, whose
!> transpose is the adjoint.
module icemodel_dual

  use icepack_kinds, only: dbl_kind
  implicit none
  private

  integer, parameter :: dbl = dbl_kind
  integer, parameter, public :: ndmax = 40
  integer, public :: nd = 1
  !$omp threadprivate(nd)

  type, public :: dual
    real(dbl) :: v = 0
    real(dbl) :: d(ndmax) = 0
  end type dual

  public :: cst, seed, assignment(=), operator(+), operator(-), operator(*), operator(/), &
            operator(**), operator(<), operator(>), operator(<=), operator(>=), &
            sqrt, exp, max, min, abs, value_of

  interface assignment(=)
    module procedure assign_r
  end interface
  interface operator(+)
    module procedure add_dd, add_dr, add_rd, pos_d
  end interface
  interface operator(-)
    module procedure sub_dd, sub_dr, sub_rd, neg_d
  end interface
  interface operator(*)
    module procedure mul_dd, mul_dr, mul_rd
  end interface
  interface operator(/)
    module procedure div_dd, div_dr, div_rd
  end interface
  interface operator(**)
    module procedure pow_di
  end interface
  interface operator(<)
    module procedure lt_dd, lt_dr, lt_rd
  end interface
  interface operator(>)
    module procedure gt_dd, gt_dr, gt_rd
  end interface
  interface operator(<=)
    module procedure le_dd, le_dr, le_rd
  end interface
  interface operator(>=)
    module procedure ge_dd, ge_dr, ge_rd
  end interface
  interface sqrt
    module procedure sqrt_d
  end interface
  interface exp
    module procedure exp_d
  end interface
  interface max
    module procedure max_dd, max_dr, max_rd
  end interface
  interface min
    module procedure min_dd, min_dr, min_rd
  end interface
  interface abs
    module procedure abs_d
  end interface

contains

  elemental function cst(x) result(r)
    real(dbl), intent(in) :: x
    type(dual) :: r
    r%v = x
    r%d = 0
  end function cst

  !> x with derivative 1 in direction i (0: none)
  elemental function seed(x, i) result(r)
    real(dbl), intent(in) :: x
    integer, intent(in) :: i
    type(dual) :: r
    r%v = x
    r%d = 0
    if (i > 0) r%d(i) = 1
  end function seed

  elemental function value_of(a) result(r)
    type(dual), intent(in) :: a
    real(dbl) :: r
    r = a%v
  end function value_of

  elemental subroutine assign_r(a, x)
    type(dual), intent(out) :: a
    real(dbl), intent(in) :: x
    a%v = x
    a%d = 0
  end subroutine assign_r

  elemental function pos_d(a) result(r)
    type(dual), intent(in) :: a
    type(dual) :: r
    r = a
  end function pos_d

  elemental function neg_d(a) result(r)
    type(dual), intent(in) :: a
    type(dual) :: r
    r%v = -a%v
    r%d(1:nd) = -a%d(1:nd)
  end function neg_d

  elemental function add_dd(a, b) result(r)
    type(dual), intent(in) :: a, b
    type(dual) :: r
    r%v = a%v + b%v
    r%d(1:nd) = a%d(1:nd) + b%d(1:nd)
  end function add_dd

  elemental function add_dr(a, b) result(r)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    type(dual) :: r
    r%v = a%v + b
    r%d(1:nd) = a%d(1:nd)
  end function add_dr

  elemental function add_rd(a, b) result(r)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: r
    r%v = a + b%v
    r%d(1:nd) = b%d(1:nd)
  end function add_rd

  elemental function sub_dd(a, b) result(r)
    type(dual), intent(in) :: a, b
    type(dual) :: r
    r%v = a%v - b%v
    r%d(1:nd) = a%d(1:nd) - b%d(1:nd)
  end function sub_dd

  elemental function sub_dr(a, b) result(r)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    type(dual) :: r
    r%v = a%v - b
    r%d(1:nd) = a%d(1:nd)
  end function sub_dr

  elemental function sub_rd(a, b) result(r)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: r
    r%v = a - b%v
    r%d(1:nd) = -b%d(1:nd)
  end function sub_rd

  elemental function mul_dd(a, b) result(r)
    type(dual), intent(in) :: a, b
    type(dual) :: r
    r%v = a%v * b%v
    r%d(1:nd) = a%d(1:nd) * b%v + a%v * b%d(1:nd)
  end function mul_dd

  elemental function mul_dr(a, b) result(r)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    type(dual) :: r
    r%v = a%v * b
    r%d(1:nd) = a%d(1:nd) * b
  end function mul_dr

  elemental function mul_rd(a, b) result(r)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: r
    r%v = a * b%v
    r%d(1:nd) = a * b%d(1:nd)
  end function mul_rd

  elemental function div_dd(a, b) result(r)
    type(dual), intent(in) :: a, b
    type(dual) :: r
    r%v = a%v / b%v
    r%d(1:nd) = (a%d(1:nd) - r%v * b%d(1:nd)) / b%v
  end function div_dd

  elemental function div_dr(a, b) result(r)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    type(dual) :: r
    r%v = a%v / b
    r%d(1:nd) = a%d(1:nd) / b
  end function div_dr

  elemental function div_rd(a, b) result(r)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: r
    r%v = a / b%v
    r%d(1:nd) = -r%v * b%d(1:nd) / b%v
  end function div_rd

  elemental function pow_di(a, n) result(r)
    type(dual), intent(in) :: a
    integer, intent(in) :: n
    type(dual) :: r
    r%v = a%v**n
    r%d(1:nd) = (n * a%v**(n - 1)) * a%d(1:nd)
  end function pow_di

  elemental function sqrt_d(a) result(r)
    type(dual), intent(in) :: a
    type(dual) :: r
    r%v = sqrt(a%v)
    r%d(1:nd) = a%d(1:nd) / (2 * r%v)
  end function sqrt_d

  elemental function exp_d(a) result(r)
    type(dual), intent(in) :: a
    type(dual) :: r
    r%v = exp(a%v)
    r%d(1:nd) = r%v * a%d(1:nd)
  end function exp_d

  elemental function abs_d(a) result(r)
    type(dual), intent(in) :: a
    type(dual) :: r
    if (a%v < 0) then
      r = -a
    else
      r = a
    endif
  end function abs_d

  ! max and min take the argument Fortran's max and min return (the first one on a tie)
  elemental function max_dd(a, b) result(r)
    type(dual), intent(in) :: a, b
    type(dual) :: r
    if (b%v > a%v) then
      r = b
    else
      r = a
    endif
  end function max_dd

  elemental function max_dr(a, b) result(r)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    type(dual) :: r
    if (b > a%v) then
      r = cst(b)
    else
      r = a
    endif
  end function max_dr

  elemental function max_rd(a, b) result(r)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: r
    if (b%v > a) then
      r = b
    else
      r = cst(a)
    endif
  end function max_rd

  elemental function min_dd(a, b) result(r)
    type(dual), intent(in) :: a, b
    type(dual) :: r
    if (b%v < a%v) then
      r = b
    else
      r = a
    endif
  end function min_dd

  elemental function min_dr(a, b) result(r)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    type(dual) :: r
    if (b < a%v) then
      r = cst(b)
    else
      r = a
    endif
  end function min_dr

  elemental function min_rd(a, b) result(r)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    type(dual) :: r
    if (b%v < a) then
      r = b
    else
      r = cst(a)
    endif
  end function min_rd

  elemental logical function lt_dd(a, b)
    type(dual), intent(in) :: a, b
    lt_dd = a%v < b%v
  end function lt_dd
  elemental logical function lt_dr(a, b)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    lt_dr = a%v < b
  end function lt_dr
  elemental logical function lt_rd(a, b)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    lt_rd = a < b%v
  end function lt_rd
  elemental logical function gt_dd(a, b)
    type(dual), intent(in) :: a, b
    gt_dd = a%v > b%v
  end function gt_dd
  elemental logical function gt_dr(a, b)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    gt_dr = a%v > b
  end function gt_dr
  elemental logical function gt_rd(a, b)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    gt_rd = a > b%v
  end function gt_rd
  elemental logical function le_dd(a, b)
    type(dual), intent(in) :: a, b
    le_dd = a%v <= b%v
  end function le_dd
  elemental logical function le_dr(a, b)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    le_dr = a%v <= b
  end function le_dr
  elemental logical function le_rd(a, b)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    le_rd = a <= b%v
  end function le_rd
  elemental logical function ge_dd(a, b)
    type(dual), intent(in) :: a, b
    ge_dd = a%v >= b%v
  end function ge_dd
  elemental logical function ge_dr(a, b)
    type(dual), intent(in) :: a
    real(dbl), intent(in) :: b
    ge_dr = a%v >= b
  end function ge_dr
  elemental logical function ge_rd(a, b)
    real(dbl), intent(in) :: a
    type(dual), intent(in) :: b
    ge_rd = a >= b%v
  end function ge_rd

end module icemodel_dual
