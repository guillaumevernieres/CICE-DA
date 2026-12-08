!> A hook in Icepack's icepack_step_therm1 (the copy of icepack_therm_vertical.F90 that the build
!> generates, external/CMakeLists.txt): called with the inputs of thermo_vertical just before each
!> category's call, when associated. The column physics TL uses it to record its trajectory.
!> Compiled into the Icepack library.
module icepack_tl_hooks

  use icepack_kinds, only: dbl_kind
  implicit none
  private

  abstract interface
    subroutine thermo_hook(n, aicen, vicen, vsnon, Tsf, zSin, zqin, zqsn, apond, hpond, flw, &
                           potT, Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef, &
                           fswsfc, fswint, Sswabs, Iswabs)
      import dbl_kind
      integer, intent(in) :: n
      real(dbl_kind), intent(in) :: aicen, vicen, vsnon, Tsf, zSin(:), zqin(:), zqsn(:)
      real(dbl_kind), intent(in) :: apond, hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss
      real(dbl_kind), intent(in) :: sst, lhcoef, shcoef, fswsfc, fswint, Sswabs(:), Iswabs(:)
    end subroutine thermo_hook
  end interface

  public :: thermo_hook
  procedure(thermo_hook), pointer, public :: icepack_tl_thermo_hook => null()

end module icepack_tl_hooks
