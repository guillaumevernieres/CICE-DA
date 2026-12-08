!> Tangent linear and adjoint of Icepack's column physics, on the branches of a trajectory.
!>
!> The trajectory is a tape: while recording, the bridge stores per substep and column the state
!> that enters the routines linearized here, and the TL/AD of a model step k replays them in
!> order (TL) or in reverse (AD). Every routine mirrors Icepack's code (icepack_therm_itd.F90) for
!> the options this model runs (ktherm = 2, kitd = 1, no floe size distribution, no
!> biogeochemistry, no isotopes, no aerosols), with every switch (max, min, if) taken as the
!> trajectory took it.
!>
!> Linearized so far, per substep:
!>   thermo_vertical (stage 2, icepack_tl_thermo.F90) the vertical thermodynamics of each
!>                  category: heat conduction, desalination, flooding, growth and melt (a, v,
!>                  vs, Tsfc, qice, sice, qsno);
!>   add_new_ice    (stage 1) frazil in the open water of category 1 (area, volume, Tsfc,
!>                  enthalpy and salinity), and the surplus spread over every category when the
!>                  open water is used up (the volumes and the vertical remapping of their
!>                  profiles);
!>   lateral_melt   (stage 1) a, v, vs times (1 - rside), rside held at the trajectory.
!> Everything else (linear_itd, cleanup_itd, ridging, radiation, ponds) is the identity for now.
!> The TL variables are aicen, vicen, vsnon and the tracers Tsfc, qice, sice, qsno; the other
!> tracers pass through unchanged. frzmlt, sss, Tf and rside are forcing: held.
!>
!> The tape of a model step holds, per substep, the inputs of thermo_vertical of each category
!> that ran it (from a hook in Icepack's icepack_step_therm1, icepack_tl_hooks.F90) and the
!> state entering add_new_ice of each column that froze or melted laterally; the TL replays a
!> substep's thermo records, then its therm2 records.
!>
!> Four departures from the exact linearization (icb_tl_set_exact(1) restores it, for the
!> tests). All are derivatives that are exact only within a range far smaller than analysis
!> increments:
!>   - the area of the new ice is held at the trajectory. Where the frazil is thicker than
!>     hfrazilmin (capped at hi0max or not) it fills all the open water, d(ai0new)/d(aice0) = 1,
!>     and the TL would close any open water an increment makes within one substep, where the
!>     model, with that much open water, falls back to hfrazilmin and closes vi0/hfrazilmin of it;
!>   - the tracers mixed by the new ice (Tsfc, q, S of category 1, and the profiles remapped by
!>     the surplus) keep the trajectory's weights: dT' = (A1/An) dT, and no term in the area or
!>     volume increments. Those terms are (T1 - T') dA1/An: in a category that is almost empty
!>     before the new ice they grow as 1/An, far beyond the change the model can make;
!>   - in a category whose area is below ahold (1e-2, icb_tl_set_hold_area), the tracers after
!>     thermo_vertical see the increment at the trajectory's thicknesses: (da, h da, hs da) in
!>     place of (da, dv, dvs). The thickness increment (dv - h da)/a grows as 1/a, and Tsfc,
!>     qsno and the top layers respond to it far beyond what the model does (Tsfcn explained
!>     -580 on the test grid in 4 h). a, v and vs keep the whole derivative. In such a category
!>     the snow-ice formation (flood_ice) also sees the trajectory's ice density: at fixed
!>     thickness the brine content of the top layers sets the freeboard, hence the snow-ice
!>     that remakes those layers, and Icepack grows that mode by 16% per substep; Icepack
!>     damps it through the response of the tracers to the volume, which this hold drops (the
!>     held TL grew 5x per hour at 1/4 deg; with the density held its largest eigenvalue is 1);
!>   - the flushing velocity of thermo_vertical is held (see icemodel_icepack_tl_thermo): it is
!>     proportional to a hydraulic head that is a near-cancellation of heights under level
!>     ponds, and its derivative made the top-layer salinity grow by 6 per substep at 1/4 deg.
module icemodel_icepack_tl

  use iso_c_binding
  use icepack_kinds, only: dbl_kind
  use icepack_parameters, only: puny, bignum, hfrazilmin, phi_init, dSin0_frazil, Tliquidus_max
  use icepack_mushy_physics, only: liquidus_temperature_mush, icepack_enthalpy_mush
  use icepack_tl_hooks, only: icepack_tl_thermo_hook
  use icemodel_icepack_tl_thermo, only: thermo_init, thermo_reclen, thermo_pack, &
       thermo_tl, thermo_ad, thermo_jac, thermo_set_hold
  use icemodel_icepack_tl_itd, only: itd_set_thick_area, itd_init, itd_reclen, itd_nin, itd_nout, itd_pack, &
       itd_tl, itd_ad, itd_forward
  implicit none
  private

  integer, parameter :: dbl = dbl_kind

  public :: tl_init, tl_recording, tl_record, tl_end_substep, tl_reclen, tl_set_column, &
            tl_record_itd

  ! sizes and tracer indices (from the bridge)
  integer :: ncat = 0, nilyr = 0, nslyr = 0, ntrcr = 0, nt_Tsfc = 0, nt_qice = 0, nt_sice = 0
  integer :: nt_qsno = 0
  real(dbl) :: hin_max1 = 0
  ! record layout: a(ncat), v(ncat), Tsfc(ncat), q(nilyr, ncat), s(nilyr, ncat), then aice0,
  ! aice, frzmlt, sss, Tf, then rsiden(ncat)
  integer :: oa, ov, oT, oq, os, oaice0, oaice, ofrz, osss, oTf, orside, reclen = 0

  type tape_step
    integer :: nsub = 0
    ! therm2 records (add_new_ice, lateral_melt)
    integer :: n = 0
    integer, allocatable :: col(:), sub(:)
    real(dbl), allocatable :: r(:, :)
    ! thermo_vertical records, per category
    integer :: nt = 0
    integer, allocatable :: tcol(:), tcat(:), tsub(:)
    real(dbl), allocatable :: tr(:, :)
    ! linear_itd records, one per column (before add_new_ice's record)
    integer :: ni = 0
    integer, allocatable :: icol(:), isub(:)
    real(dbl), allocatable :: ir(:, :)
  end type tape_step
  type(tape_step), allocatable :: tape(:)
  real(dbl) :: tape_dt = 0
  logical :: recording = .false.
  logical :: exact = .false.          ! the exact linearization (tests), see above
  integer :: rec_k = 0, rec_sub = 0
  ! the records of the substep being run: one slot per column
  real(dbl), allocatable :: buf(:, :)
  logical, allocatable :: buf_on(:)
  real(dbl), allocatable :: tbuf(:, :, :)
  logical, allocatable :: tbuf_on(:, :)
  integer :: treclen = 0
  ! the column whose physics runs (set by the bridge in its parallel loop)
  integer :: cur_col = 0
  !$omp threadprivate(cur_col)
  logical :: use_thermo = .true.      ! stage 2 on (icb_tl_set_thermo, for comparisons)
  logical :: use_itd = .true.         ! stage 3 on (icb_tl_set_itd, for comparisons)
  real(dbl), allocatable :: ibuf(:, :)
  logical, allocatable :: ibuf_on(:)
  integer :: ireclen = 0
  real(dbl) :: gain_norm0 = 0
  logical :: gain_dump = .false.
  integer :: gain_col = -1
  real(dbl) :: gain_thr = 0          ! diagnostics (ICEMODEL_TL_GAIN): records amplifying more
  real(dbl) :: ahold = 1.0e-2_dbl     ! categories below: thermo tracers at fixed thickness
  real(dbl) :: ahold_itd = 5.0e-2_dbl ! the same for linear_itd (icemodel_icepack_tl_itd)

  ! add_new_ice (ktherm = 2, no FSD): the trajectory's values and switches
  type ani_traj
    logical :: active = .false.      ! vi0new > 0
    integer :: icase = 0             ! 1: open water, 2: thickness cap hi0max, 3: no open water
    logical :: bh = .false.          ! hi0new = vi0new / ai0mod (not hfrazilmin)
    logical :: open_pos = .false.    ! aice0 = 1 - aice (not 0)
    real(dbl) :: aice = 0, aice0 = 0, vi0 = 0, qi0 = 0, Si0 = 0, hi0max = 0, hi0new = 0
    real(dbl) :: ai0new = 0, vin1 = 0, hsurp = 0, vsurp = 0
    logical :: cat1 = .false.        ! ice added to category 1
    logical :: tcap = .false.        ! Tsfc of category 1 capped at 0
    real(dbl) :: area1 = 0, vice1 = 0, An = 0, Vn = 0, Tp = 0, T1 = 0
  end type ani_traj

contains

  ! ---------------------------------------------------------------------------------------------
  subroutine tl_init(ncat_in, nilyr_in, nslyr_in, ntrcr_in, nt_Tsfc_in, nt_qice_in, nt_sice_in, &
                     nt_qsno_in, hin_max_in)
    integer, intent(in) :: ncat_in, nilyr_in, nslyr_in, ntrcr_in, nt_Tsfc_in, nt_qice_in
    integer, intent(in) :: nt_sice_in, nt_qsno_in
    real(dbl), intent(in) :: hin_max_in(0:)
    ncat = ncat_in; nilyr = nilyr_in; nslyr = nslyr_in; ntrcr = ntrcr_in
    nt_Tsfc = nt_Tsfc_in; nt_qice = nt_qice_in; nt_sice = nt_sice_in; nt_qsno = nt_qsno_in
    call thermo_init(nilyr, nslyr)
    treclen = thermo_reclen()
    icepack_tl_thermo_hook => thermo_hook
    hin_max1 = hin_max_in(1)
    call itd_init(ncat, nilyr, nslyr, hin_max_in)
    ireclen = itd_reclen()
    call thermo_set_hold(.not. exact)
    block
      character(len=32) :: ev
      integer :: st
      real(dbl) :: hthick
      call get_environment_variable('ICEMODEL_TL_GAIN', ev, status=st)
      if (st == 0) read(ev, *) gain_thr
      call get_environment_variable('ICEMODEL_TL_WATCH', ev, status=st)
      if (st == 0) read(ev, *) gain_col
      call get_environment_variable('ICEMODEL_TL_AHOLD', ev, status=st)
      if (st == 0) read(ev, *) ahold
      call get_environment_variable('ICEMODEL_TL_AHOLD_ITD', ev, status=st)
      if (st == 0) read(ev, *) ahold_itd
      call get_environment_variable('ICEMODEL_TL_AHOLD_THICK', ev, status=st)
      if (st == 0) then
        read(ev, *) hthick
        call itd_set_thick_area(hthick)
      endif
      call get_environment_variable('ICEMODEL_TL_DUMP', ev, status=st)
      gain_dump = st == 0
      call get_environment_variable('ICEMODEL_TL_ITD', ev, status=st)
      if (st == 0) use_itd = trim(ev) /= '0'
      call get_environment_variable('ICEMODEL_TL_THERMO', ev, status=st)
      if (st == 0) use_thermo = trim(ev) /= '0'
    end block
    oa = 0; ov = ncat; oT = 2 * ncat; oq = 3 * ncat; os = oq + nilyr * ncat
    oaice0 = os + nilyr * ncat + 1; oaice = oaice0 + 1; ofrz = oaice + 1; osss = ofrz + 1
    oTf = osss + 1; orside = oTf
    reclen = orside + ncat
  end subroutine tl_init

  integer function tl_reclen()
    tl_reclen = reclen
  end function tl_reclen

  logical function tl_recording()
    tl_recording = recording
  end function tl_recording

  !> The column whose physics the calling thread runs next
  subroutine tl_set_column(i)
    integer, intent(in) :: i
    cur_col = i
  end subroutine tl_set_column

  !> Icepack's hook before thermo_vertical of category n (in the bridge's parallel loop)
  subroutine thermo_hook(n, aicen, vicen, vsnon, Tsf, zSin, zqin, zqsn, apond, hpond, flw, potT, &
                         Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef, fswsfc, fswint, &
                         Sswabs, Iswabs)
    integer, intent(in) :: n
    real(dbl), intent(in) :: aicen, vicen, vsnon, Tsf, zSin(:), zqin(:), zqsn(:)
    real(dbl), intent(in) :: apond, hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss
    real(dbl), intent(in) :: sst, lhcoef, shcoef, fswsfc, fswint, Sswabs(:), Iswabs(:)
    if (.not. recording .or. .not. use_thermo) return
    if (cur_col < 1) return
    call thermo_pack(tbuf(:, n, cur_col), aicen, vicen, vsnon, Tsf, zSin, zqin, zqsn, apond, &
                     hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef, &
                     fswsfc, fswint, Sswabs, Iswabs)
    tbuf_on(n, cur_col) = .true.
  end subroutine thermo_hook

  !> The state entering linear_itd in column i, with the areas and volumes before the vertical
  !> thermodynamics
  subroutine tl_record_itd(i, aicen_init, vicen_init, aicen, vicen, vsnon, trcrn, Tf)
    integer, intent(in) :: i
    real(dbl), intent(in) :: aicen_init(:), vicen_init(:), aicen(:), vicen(:), vsnon(:)
    real(dbl), intent(in) :: trcrn(:, :), Tf
    if (.not. recording .or. .not. use_itd) return
    call itd_pack(ibuf(:, i), aicen_init, vicen_init, aicen, vicen, vsnon, &
                  trcrn(nt_Tsfc, 1:ncat), trcrn(nt_qice:nt_qice + nilyr - 1, 1:ncat), &
                  trcrn(nt_sice:nt_sice + nilyr - 1, 1:ncat), &
                  trcrn(nt_qsno:nt_qsno + nslyr - 1, 1:ncat), Tf)
    ibuf_on(i) = .true.
  end subroutine tl_record_itd

  !> The state entering add_new_ice and lateral_melt in column i (from inside the parallel loop:
  !> every column has its own slot)
  subroutine tl_record(i, aicen, vicen, trcrn, aice0, aice, frzmlt, sss, Tf, rsiden)
    integer, intent(in) :: i
    real(dbl), intent(in) :: aicen(:), vicen(:), trcrn(:, :), aice0, aice, frzmlt, sss, Tf
    real(dbl), intent(in) :: rsiden(:)
    integer :: n
    if (.not. recording) return
    if (.not. (frzmlt > 0 .or. any(rsiden > 0))) return
    call pack_record(buf(:, i), aicen, vicen, trcrn, aice0, aice, frzmlt, sss, Tf, rsiden)
    buf_on(i) = .true.
  end subroutine tl_record

  subroutine pack_record(r, aicen, vicen, trcrn, aice0, aice, frzmlt, sss, Tf, rsiden)
    real(dbl), intent(out) :: r(:)
    real(dbl), intent(in) :: aicen(:), vicen(:), trcrn(:, :), aice0, aice, frzmlt, sss, Tf
    real(dbl), intent(in) :: rsiden(:)
    integer :: n
    r(oa + 1:oa + ncat) = aicen
    r(ov + 1:ov + ncat) = vicen
    do n = 1, ncat
      r(oT + n) = trcrn(nt_Tsfc, n)
      r(oq + (n - 1) * nilyr + 1:oq + n * nilyr) = trcrn(nt_qice:nt_qice + nilyr - 1, n)
      r(os + (n - 1) * nilyr + 1:os + n * nilyr) = trcrn(nt_sice:nt_sice + nilyr - 1, n)
    enddo
    r(oaice0) = aice0
    r(oaice) = aice
    r(ofrz) = frzmlt
    r(osss) = sss
    r(oTf) = Tf
    r(orside + 1:orside + ncat) = rsiden
  end subroutine pack_record

  !> After the parallel loop of a substep: the substep's records appended to the step's tape
  subroutine tl_end_substep(dt)
    real(dbl), intent(in) :: dt
    integer :: i, m, cap
    integer, allocatable :: ic(:), is(:)
    real(dbl), allocatable :: rr(:, :)
    if (.not. recording) return
    tape_dt = dt
    associate (t => tape(rec_k))
      m = t%n + count(buf_on)
      cap = 0
      if (allocated(t%col)) cap = size(t%col)
      if (m > cap) then
        cap = max(m, 2 * cap, 64)
        allocate(ic(cap), is(cap), rr(reclen, cap))
        if (t%n > 0) then
          ic(1:t%n) = t%col(1:t%n)
          is(1:t%n) = t%sub(1:t%n)
          rr(:, 1:t%n) = t%r(:, 1:t%n)
        endif
        call move_alloc(ic, t%col)
        call move_alloc(is, t%sub)
        call move_alloc(rr, t%r)
      endif
      do i = 1, size(buf_on)
        if (.not. buf_on(i)) cycle
        t%n = t%n + 1
        t%col(t%n) = i
        t%sub(t%n) = rec_sub
        t%r(:, t%n) = buf(:, i)
      enddo
    end associate
    buf_on = .false.
    call append_thermo(tape(rec_k))
    call append_itd(tape(rec_k))
    tape(rec_k)%nsub = rec_sub + 1
    rec_sub = rec_sub + 1
  end subroutine tl_end_substep

  subroutine append_thermo(t)
    type(tape_step), intent(inout) :: t
    integer :: i, n, m, cap
    integer, allocatable :: ic(:), ia(:), is(:)
    real(dbl), allocatable :: rr(:, :)
    m = t%nt + count(tbuf_on)
    cap = 0
    if (allocated(t%tcol)) cap = size(t%tcol)
    if (m > cap) then
      cap = max(m, 2 * cap, 64)
      allocate(ic(cap), ia(cap), is(cap), rr(treclen, cap))
      if (t%nt > 0) then
        ic(1:t%nt) = t%tcol(1:t%nt)
        ia(1:t%nt) = t%tcat(1:t%nt)
        is(1:t%nt) = t%tsub(1:t%nt)
        rr(:, 1:t%nt) = t%tr(:, 1:t%nt)
      endif
      call move_alloc(ic, t%tcol)
      call move_alloc(ia, t%tcat)
      call move_alloc(is, t%tsub)
      call move_alloc(rr, t%tr)
    endif
    do i = 1, size(tbuf_on, 2)
      do n = 1, ncat
        if (.not. tbuf_on(n, i)) cycle
        t%nt = t%nt + 1
        t%tcol(t%nt) = i
        t%tcat(t%nt) = n
        t%tsub(t%nt) = rec_sub
        t%tr(:, t%nt) = tbuf(:, n, i)
      enddo
    enddo
    tbuf_on = .false.
  end subroutine append_thermo

  subroutine append_itd(t)
    type(tape_step), intent(inout) :: t
    integer :: i, m, cap
    integer, allocatable :: ic(:), is(:)
    real(dbl), allocatable :: rr(:, :)
    m = t%ni + count(ibuf_on)
    cap = 0
    if (allocated(t%icol)) cap = size(t%icol)
    if (m > cap) then
      cap = max(m, 2 * cap, 64)
      allocate(ic(cap), is(cap), rr(ireclen, cap))
      if (t%ni > 0) then
        ic(1:t%ni) = t%icol(1:t%ni)
        is(1:t%ni) = t%isub(1:t%ni)
        rr(:, 1:t%ni) = t%ir(:, 1:t%ni)
      endif
      call move_alloc(ic, t%icol)
      call move_alloc(is, t%isub)
      call move_alloc(rr, t%ir)
    endif
    do i = 1, size(ibuf_on)
      if (.not. ibuf_on(i)) cycle
      t%ni = t%ni + 1
      t%icol(t%ni) = i
      t%isub(t%ni) = rec_sub
      t%ir(:, t%ni) = ibuf(:, i)
    enddo
    ibuf_on = .false.
  end subroutine append_itd

  ! ---------------------------------------------------------------------------------------------
  ! C interface

  !> 1: the exact linearization of add_new_ice; 0 (default): the area of the new ice and the
  !> weights of the mixed tracers held at the trajectory
  subroutine icb_tl_set_exact(flag) bind(C, name='icb_tl_set_exact')
    integer(c_int), value, intent(in) :: flag
    exact = flag /= 0
    call thermo_set_hold(.not. exact)
  end subroutine icb_tl_set_exact

  !> A new tape of nsteps model steps (the previous one dropped), for ncol columns
  subroutine icb_tape_reset(nsteps, ncol) bind(C, name='icb_tape_reset')
    integer(c_int), value, intent(in) :: nsteps, ncol
    if (allocated(tape)) deallocate(tape)
    allocate(tape(0:max(nsteps, 1) - 1))
    if (allocated(buf)) deallocate(buf, buf_on)
    allocate(buf(reclen, ncol), buf_on(ncol))
    buf_on = .false.
    if (allocated(tbuf)) deallocate(tbuf, tbuf_on)
    allocate(tbuf(treclen, ncat, ncol), tbuf_on(ncat, ncol))
    tbuf_on = .false.
    if (allocated(ibuf)) deallocate(ibuf, ibuf_on)
    allocate(ibuf(ireclen, ncol), ibuf_on(ncol))
    ibuf_on = .false.
    recording = .false.
  end subroutine icb_tape_reset

  !> Record the substeps that follow as model step k (0-based), until icb_tape_stop
  subroutine icb_tape_start(k) bind(C, name='icb_tape_start')
    integer(c_int), value, intent(in) :: k
    rec_k = k
    rec_sub = 0
    tape(k)%n = 0
    tape(k)%nt = 0
    tape(k)%ni = 0
    tape(k)%nsub = 0
    buf_on = .false.
    tbuf_on = .false.
    ibuf_on = .false.
    recording = .true.
  end subroutine icb_tape_start

  subroutine icb_tape_stop() bind(C, name='icb_tape_stop')
    recording = .false.
  end subroutine icb_tape_stop

  !> Records and size (bytes) of step k's tape
  subroutine icb_tape_size(k, nrec, bytes) bind(C, name='icb_tape_size')
    integer(c_int), value, intent(in) :: k
    integer(c_long), intent(out) :: nrec, bytes
    nrec = tape(k)%n + tape(k)%nt + tape(k)%ni
    bytes = int(tape(k)%n, c_long) * (reclen * 8 + 8) + &
            int(tape(k)%nt, c_long) * (treclen * 8 + 12) + &
            int(tape(k)%ni, c_long) * (ireclen * 8 + 8)
  end subroutine icb_tape_size

  !> dx <- L_k dx (adjoint = 0) or L_k' dx (adjoint = 1) on the columns' increments:
  !> da, dv, dvs (ncat, ncol) and dtrcrn (ntrcr, ncat, ncol)
  subroutine icb_tl_step(k, adjoint, ncol, da, dv, dvs, dtrcrn) bind(C, name='icb_tl_step')
    integer(c_int), value, intent(in) :: k, adjoint, ncol
    real(c_double), intent(inout) :: da(ncat, ncol), dv(ncat, ncol), dvs(ncat, ncol)
    real(c_double), intent(inout) :: dtrcrn(ntrcr, ncat, ncol)
    ! linear_itd's aicen_init, vicen_init: the increments (TL) or adjoints (AD) at the start of
    ! the substep, of the columns with a linear_itd record
    real(dbl), allocatable :: dai(:, :), dvi(:, :)
    integer :: i, s, jt, j2, ji, j
    allocate(dai(ncat, ncol), dvi(ncat, ncol))
    associate (t => tape(k))
      if (adjoint == 0) then
        jt = 1; j2 = 1; ji = 1
        do s = 0, t%nsub - 1
          j = ji
          do while (j <= t%ni)
            if (t%isub(j) /= s) exit
            i = t%icol(j)
            dai(:, i) = da(:, i)
            dvi(:, i) = dv(:, i)
            j = j + 1
          enddo
          do while (jt <= t%nt)
            if (t%tsub(jt) /= s) exit
            i = t%tcol(jt)
            if (gain_thr > 0) call gain_in(t%tcat(jt), da(:, i), dv(:, i), dvs(:, i), &
                                           dtrcrn(:, :, i))
            call cat_apply(t%tr(:, jt), .false., t%tcat(jt), da(:, i), dv(:, i), dvs(:, i), &
                           dtrcrn(:, :, i))
            if (gain_thr > 0) call gain_out(k, s, i, t%tcat(jt), t%tr(:, jt), da(:, i), &
                                            dv(:, i), dvs(:, i), dtrcrn(:, :, i))
            jt = jt + 1
          enddo
          do while (ji <= t%ni)
            if (t%isub(ji) /= s) exit
            i = t%icol(ji)
            if (gain_thr > 0) call itd_gain_in(da(:, i), dv(:, i), dvs(:, i), dtrcrn(:, :, i))
            call itd_apply(t%ir(:, ji), .false., da(:, i), dv(:, i), dvs(:, i), &
                           dtrcrn(:, :, i), dai(:, i), dvi(:, i))
            if (gain_thr > 0) call itd_gain_out(k, s, i, t%ir(:, ji), da(:, i), dv(:, i), &
                                                dvs(:, i), dtrcrn(:, :, i))
            ji = ji + 1
          enddo
          do while (j2 <= t%n)
            if (t%sub(j2) /= s) exit
            i = t%col(j2)
            call record_tl(t%r(:, j2), tape_dt, da(:, i), dv(:, i), dvs(:, i), dtrcrn(:, :, i))
            j2 = j2 + 1
          enddo
        enddo
        if (gain_thr > 0) then
          ! the largest increment of this task after the step
          block
            real(dbl) :: g, gmax
            integer :: ii, nn, im, nm
            gmax = 0; im = 0; nm = 0
            do ii = 1, ncol
              do nn = 1, ncat
                g = scaled_norm(nn, da(:, ii), dv(:, ii), dvs(:, ii), dtrcrn(:, :, ii))
                if (g > gmax) then
                  gmax = g; im = ii; nm = nn
                endif
              enddo
            enddo
            if (gmax > 1.0e3_dbl) write(*, '(a,i4,a,i7,i3,a,es10.2,a,8es11.3)') 'TL_MAX step', k, &
                 ' col cat', im, nm, ' norm', gmax, ' da dv dvs dTsf dq1 dS1 dqs', da(nm, im), &
                 dv(nm, im), dvs(nm, im), dtrcrn(nt_Tsfc, nm, im), dtrcrn(nt_qice, nm, im), &
                 dtrcrn(nt_sice, nm, im), dtrcrn(nt_qsno, nm, im)
          end block
        endif
      else
        jt = t%nt; j2 = t%n; ji = t%ni
        do s = t%nsub - 1, 0, -1
          do while (j2 >= 1)
            if (t%sub(j2) /= s) exit
            i = t%col(j2)
            call record_ad(t%r(:, j2), tape_dt, da(:, i), dv(:, i), dvs(:, i), dtrcrn(:, :, i))
            j2 = j2 - 1
          enddo
          j = ji
          do while (ji >= 1)
            if (t%isub(ji) /= s) exit
            i = t%icol(ji)
            call itd_apply(t%ir(:, ji), .true., da(:, i), dv(:, i), dvs(:, i), &
                           dtrcrn(:, :, i), dai(:, i), dvi(:, i))
            ji = ji - 1
          enddo
          do while (jt >= 1)
            if (t%tsub(jt) /= s) exit
            i = t%tcol(jt)
            call cat_apply(t%tr(:, jt), .true., t%tcat(jt), da(:, i), dv(:, i), dvs(:, i), &
                           dtrcrn(:, :, i))
            jt = jt - 1
          enddo
          ! the adjoints of aicen_init, vicen_init join those at the start of the substep
          do while (j > ji)
            i = t%icol(j)
            da(:, i) = da(:, i) + dai(:, i)
            dv(:, i) = dv(:, i) + dvi(:, i)
            j = j - 1
          enddo
        enddo
      endif
    end associate
  end subroutine icb_tl_step

  ! diagnostics: the scaled norm of a category's increment before and after its thermo record
  real(dbl) function scaled_norm(n, da, dv, dvs, dtrc)
    integer, intent(in) :: n
    real(dbl), intent(in) :: da(:), dv(:), dvs(:), dtrc(:, :)
    scaled_norm = (da(n) / 0.01_dbl)**2 + (dv(n) / 0.01_dbl)**2 + (dvs(n) / 0.003_dbl)**2 + &
                  (dtrc(nt_Tsfc, n) / 0.5_dbl)**2 + &
                  sum((dtrc(nt_qice:nt_qice + nilyr - 1, n) / 1.0e6_dbl)**2) + &
                  sum((dtrc(nt_sice:nt_sice + nilyr - 1, n) / 0.5_dbl)**2) + &
                  sum((dtrc(nt_qsno:nt_qsno + nslyr - 1, n) / 3.0e5_dbl)**2)
    scaled_norm = sqrt(scaled_norm)
  end function scaled_norm

  ! debug: the gain of linear_itd's TL on a column (sum over categories of scaled_norm)
  subroutine itd_gain_in(da, dv, dvs, dtrc)
    real(dbl), intent(in) :: da(:), dv(:), dvs(:), dtrc(:, :)
    integer :: n
    gain_norm0 = 0
    do n = 1, ncat
      gain_norm0 = gain_norm0 + scaled_norm(n, da, dv, dvs, dtrc)
    enddo
  end subroutine itd_gain_in

  subroutine itd_gain_out(k, s, i, r, da, dv, dvs, dtrc)
    integer, intent(in) :: k, s, i
    real(dbl), intent(in) :: r(:), da(:), dv(:), dvs(:), dtrc(:, :)
    real(dbl) :: g
    integer :: n
    if (gain_norm0 <= 1.0e-30_dbl) return
    g = 0
    do n = 1, ncat
      g = g + scaled_norm(n, da, dv, dvs, dtrc)
    enddo
    g = g / gain_norm0
    if (gain_dump .and. (g > 50 .or. (i == gain_col))) then
      block
        character(len=16) :: rank
        integer :: u, st
        call get_environment_variable('SLURM_PROCID', rank, status=st)
        if (st /= 0) rank = '0'
        open(newunit=u, file='itd_gain_records.'//trim(rank)//'.txt', position='append')
        write(u, '(es10.3,1x,3i6,1x,es12.4,1x,*(es24.16e3,1x))') g, k, s, i, gain_norm0, r
        close(u)
      end block
    endif
    if (g > gain_thr .or. i == gain_col) write(*, '(a,3i7,es10.2,a,es10.2)') &
         'ITD_GAIN k s col', k, s, i, g, ' |in|', gain_norm0
  end subroutine itd_gain_out

  subroutine gain_in(n, da, dv, dvs, dtrc)
    integer, intent(in) :: n
    real(dbl), intent(in) :: da(:), dv(:), dvs(:), dtrc(:, :)
    gain_norm0 = scaled_norm(n, da, dv, dvs, dtrc)
  end subroutine gain_in

  subroutine gain_out(k, s, i, n, r, da, dv, dvs, dtrc)
    integer, intent(in) :: k, s, i, n
    real(dbl), intent(in) :: r(:), da(:), dv(:), dvs(:), dtrc(:, :)
    real(dbl) :: g
    if (gain_norm0 <= 1.0e-30_dbl) return
    g = scaled_norm(n, da, dv, dvs, dtrc) / gain_norm0
    if (gain_dump .and. ((g > gain_thr .and. g > 50) .or. (i == gain_col))) then
      ! the record, for the unit test's replay (THERMO_RECORDS)
      block
        character(len=16) :: rank
        integer :: u, st
        call get_environment_variable('SLURM_PROCID', rank, status=st)
        if (st /= 0) rank = '0'
        open(newunit=u, file='tl_gain_records.'//trim(rank)//'.txt', position='append')
        write(u, '(es10.3,1x,3i6,1x,es12.4,1x,*(es24.16e3,1x))') g, k, s, i, gain_norm0, r
        close(u)
      end block
    endif
    if (g > gain_thr .or. i == gain_col) write(*, '(a,4i7,es10.2,a,3es11.3,f8.3,es11.3,a,es10.2,a,es10.2)') &
         'TL_GAIN k s col cat', k, s, i, n, g, ' a h hs Tsf q1', r(1), r(2) / r(1), &
         r(3) / r(1), r(4), r(5), ' |in|', gain_norm0, ' Tsf out', dtrc(nt_Tsfc, n)
  end subroutine gain_out

  !> linear_itd's TL or adjoint on a column's increments. TL: dai, dvi in (the increments of
  !> aicen_init, vicen_init). Adjoint: dai, dvi out (their adjoints)
  subroutine itd_apply(r, adjoint, da, dv, dvs, dtrc, dai, dvi)
    real(dbl), intent(in) :: r(:)
    logical, intent(in) :: adjoint
    real(dbl), intent(inout) :: da(:), dv(:), dvs(:), dtrc(:, :), dai(:), dvi(:)
    real(dbl) :: x(ncat * (6 + 2 * nilyr + nslyr)), y(ncat * (4 + 2 * nilyr + nslyr)), hold
    integer :: n, o, ns
    ns = 4 + 2 * nilyr + nslyr
    hold = ahold_itd
    if (exact) hold = 0
    do n = 1, ncat
      o = (n - 1) * ns
      y(o + 1) = da(n); y(o + 2) = dv(n); y(o + 3) = dvs(n); y(o + 4) = dtrc(nt_Tsfc, n)
      y(o + 5:o + 4 + nilyr) = dtrc(nt_qice:nt_qice + nilyr - 1, n)
      y(o + 5 + nilyr:o + 4 + 2 * nilyr) = dtrc(nt_sice:nt_sice + nilyr - 1, n)
      y(o + 5 + 2 * nilyr:o + ns) = dtrc(nt_qsno:nt_qsno + nslyr - 1, n)
    enddo
    if (adjoint) then
      call itd_ad(r, y, x, hold)
      dai = x(ncat * ns + 1:ncat * ns + ncat)
      dvi = x(ncat * ns + ncat + 1:ncat * ns + 2 * ncat)
    else
      x(1:ncat * ns) = y
      x(ncat * ns + 1:ncat * ns + ncat) = dai
      x(ncat * ns + ncat + 1:ncat * ns + 2 * ncat) = dvi
      call itd_tl(r, x, y, hold)
      x(1:ncat * ns) = y
    endif
    do n = 1, ncat
      o = (n - 1) * ns
      da(n) = x(o + 1); dv(n) = x(o + 2); dvs(n) = x(o + 3); dtrc(nt_Tsfc, n) = x(o + 4)
      dtrc(nt_qice:nt_qice + nilyr - 1, n) = x(o + 5:o + 4 + nilyr)
      dtrc(nt_sice:nt_sice + nilyr - 1, n) = x(o + 5 + nilyr:o + 4 + 2 * nilyr)
      dtrc(nt_qsno:nt_qsno + nslyr - 1, n) = x(o + 5 + 2 * nilyr:o + ns)
    enddo
  end subroutine itd_apply

  !> 0: linear_itd's TL off (for comparisons); 1 (default): on
  subroutine icb_tl_set_itd(flag) bind(C, name='icb_tl_set_itd')
    integer(c_int), value, intent(in) :: flag
    use_itd = flag /= 0
  end subroutine icb_tl_set_itd

  ! For the tests of linear_itd's TL: a column's record, its TL or adjoint, and the mirror
  integer(c_int) function icb_itd_reclen() bind(C, name='icb_itd_reclen')
    icb_itd_reclen = ireclen
  end function icb_itd_reclen

  subroutine icb_itd_pack(ai, vi, a, v, vs, trc, Tf, r) bind(C, name='icb_itd_pack')
    real(c_double), intent(in) :: ai(ncat), vi(ncat), a(ncat), v(ncat), vs(ncat)
    real(c_double), intent(in) :: trc(ntrcr, ncat)
    real(c_double), value, intent(in) :: Tf
    real(c_double), intent(out) :: r(ireclen)
    call itd_pack(r, ai, vi, a, v, vs, trc(nt_Tsfc, :), trc(nt_qice:nt_qice + nilyr - 1, :), &
                  trc(nt_sice:nt_sice + nilyr - 1, :), trc(nt_qsno:nt_qsno + nslyr - 1, :), Tf)
  end subroutine icb_itd_pack

  !> TL (adjoint = 0): dai, dvi in; adjoint: out
  subroutine icb_itd_apply(r, adjoint, da, dv, dvs, dtrc, dai, dvi) bind(C, name='icb_itd_apply')
    real(c_double), intent(in) :: r(ireclen)
    integer(c_int), value, intent(in) :: adjoint
    real(c_double), intent(inout) :: da(ncat), dv(ncat), dvs(ncat), dtrc(ntrcr, ncat)
    real(c_double), intent(inout) :: dai(ncat), dvi(ncat)
    call itd_apply(r, adjoint /= 0, da, dv, dvs, dtrc, dai, dvi)
  end subroutine icb_itd_apply

  !> The mirror's state after linear_itd: a, v, vs and the TL tracers of trc
  subroutine icb_itd_mirror(r, a, v, vs, trc) bind(C, name='icb_itd_mirror')
    real(c_double), intent(in) :: r(ireclen)
    real(c_double), intent(inout) :: a(ncat), v(ncat), vs(ncat), trc(ntrcr, ncat)
    real(dbl) :: y(ncat * (4 + 2 * nilyr + nslyr))
    integer :: n, o, ns
    ns = 4 + 2 * nilyr + nslyr
    call itd_forward(r, y)
    do n = 1, ncat
      o = (n - 1) * ns
      a(n) = y(o + 1); v(n) = y(o + 2); vs(n) = y(o + 3); trc(nt_Tsfc, n) = y(o + 4)
      trc(nt_qice:nt_qice + nilyr - 1, n) = y(o + 5:o + 4 + nilyr)
      trc(nt_sice:nt_sice + nilyr - 1, n) = y(o + 5 + nilyr:o + 4 + 2 * nilyr)
      trc(nt_qsno:nt_qsno + nslyr - 1, n) = y(o + 5 + 2 * nilyr:o + ns)
    enddo
  end subroutine icb_itd_mirror

  !> thermo_vertical's TL or adjoint of category n of a column, on its increments
  subroutine cat_apply(r, adjoint, n, da, dv, dvs, dtrc)
    real(dbl), intent(in) :: r(:)
    logical, intent(in) :: adjoint
    integer, intent(in) :: n
    real(dbl), intent(inout) :: da(:), dv(:), dvs(:), dtrc(:, :)
    real(dbl) :: x(4 + 2 * nilyr + nslyr), y(4 + 2 * nilyr + nslyr)
    real(dbl) :: jac(4 + 2 * nilyr + nslyr, 4 + 2 * nilyr + nslyr), h, hs
    integer :: oq, os, oqs, ns
    oq = 4; os = oq + nilyr; oqs = os + nilyr; ns = 4 + 2 * nilyr + nslyr
    x(1) = da(n); x(2) = dv(n); x(3) = dvs(n); x(4) = dtrc(nt_Tsfc, n)
    x(oq + 1:oq + nilyr) = dtrc(nt_qice:nt_qice + nilyr - 1, n)
    x(os + 1:os + nilyr) = dtrc(nt_sice:nt_sice + nilyr - 1, n)
    x(oqs + 1:oqs + nslyr) = dtrc(nt_qsno:nt_qsno + nslyr - 1, n)
    ! the TL and the adjoint both apply the record's Jacobian: one transposes the other to
    ! roundoff (applying the duals in one direction differs from it by the chain's roundoff)
    call thermo_jac(r, tape_dt, jac, .not. exact .and. r(1) < ahold)
    if (.not. exact .and. r(1) < ahold) then
      ! a nearly empty category: its tracers (rows 4:) see the increment at the trajectory's
      ! thicknesses, P x = (da, h da, hs da, tracers); its a, v, vs (rows 1:3) see all of it;
      ! the ice density of flood_ice is held (thermo_jac)
      h = r(2) / r(1); hs = r(3) / r(1)
      jac(4:ns, 1) = jac(4:ns, 1) + h * jac(4:ns, 2) + hs * jac(4:ns, 3)
      jac(4:ns, 2:3) = 0
    endif
    if (adjoint) then
      y = matmul(x, jac)
    else
      y = matmul(jac, x)
    endif
    x = y
    da(n) = x(1); dv(n) = x(2); dvs(n) = x(3); dtrc(nt_Tsfc, n) = x(4)
    dtrc(nt_qice:nt_qice + nilyr - 1, n) = x(oq + 1:oq + nilyr)
    dtrc(nt_sice:nt_sice + nilyr - 1, n) = x(os + 1:os + nilyr)
    dtrc(nt_qsno:nt_qsno + nslyr - 1, n) = x(oqs + 1:oqs + nslyr)
  end subroutine cat_apply

  !> The areas below which a category's thermodynamics TL (a) and linear_itd's TL (a_itd) hold
  !> its thicknesses
  subroutine icb_tl_set_hold_area(a, a_itd) bind(C, name='icb_tl_set_hold_area')
    real(c_double), value, intent(in) :: a, a_itd
    ahold = a
    ahold_itd = a_itd
  end subroutine icb_tl_set_hold_area

  !> 0: the thermodynamics TL off (stages 1 only, for comparisons); 1 (default): on
  subroutine icb_tl_set_thermo(flag) bind(C, name='icb_tl_set_thermo')
    integer(c_int), value, intent(in) :: flag
    use_thermo = flag /= 0
  end subroutine icb_tl_set_thermo

  !> One record's TL (adjoint = 0) or adjoint (1), for the tests: r(reclen) as a recorded state
  subroutine icb_tl_record(r, dt, adjoint, da, dv, dvs, dtrcrn) bind(C, name='icb_tl_record')
    real(c_double), intent(in) :: r(*)
    real(c_double), value, intent(in) :: dt
    integer(c_int), value, intent(in) :: adjoint
    real(c_double), intent(inout) :: da(ncat), dv(ncat), dvs(ncat), dtrcrn(ntrcr, ncat)
    if (adjoint == 0) then
      call record_tl(r(1:reclen), dt, da, dv, dvs, dtrcrn)
    else
      call record_ad(r(1:reclen), dt, da, dv, dvs, dtrcrn)
    endif
  end subroutine icb_tl_record

  !> For the tests: the record of a column state (a, v (ncat), trc (ntrcr, ncat)), aice and aice0
  !> aggregated from a, and the forcing
  subroutine icb_tl_pack_record(a, v, trc, frzmlt, sss, Tf, rsiden, r) &
       bind(C, name='icb_tl_pack_record')
    real(c_double), intent(in) :: a(ncat), v(ncat), trc(ntrcr, ncat), rsiden(ncat)
    real(c_double), value, intent(in) :: frzmlt, sss, Tf
    real(c_double), intent(out) :: r(reclen)
    call pack_record(r, a, v, trc, max(1 - sum(a), 0.0_dbl), sum(a), frzmlt, sss, Tf, rsiden)
  end subroutine icb_tl_pack_record

  !> For the tests: the branch of add_new_ice a record takes: 0 (no frazil), 1 (open water),
  !> 2 (capped at hi0max) or 3 (no open water), plus 10 if the frazil is hfrazilmin thick, plus
  !> 100 if a surplus is spread over the categories
  integer(c_int) function icb_tl_branch(r, dt) bind(C, name='icb_tl_branch')
    real(c_double), intent(in) :: r(*)
    real(c_double), value, intent(in) :: dt
    type(ani_traj) :: tr
    real(dbl) :: v(ncat), q(nilyr, ncat), s(nilyr, ncat)
    call ani_forward(r(1:reclen), dt, tr, v, q, s)
    icb_tl_branch = tr%icase
    if (tr%icase == 1 .and. .not. tr%bh) icb_tl_branch = icb_tl_branch + 10
    if (tr%hsurp > 0) icb_tl_branch = icb_tl_branch + 100
  end function icb_tl_branch

  integer(c_int) function icb_tl_reclen() bind(C, name='icb_tl_reclen')
    icb_tl_reclen = reclen
  end function icb_tl_reclen

  ! ---------------------------------------------------------------------------------------------
  ! One record: add_new_ice, then lateral_melt

  subroutine record_tl(r, dt, da, dv, dvs, dtrc)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(inout) :: da(:), dv(:), dvs(:), dtrc(:, :)
    real(dbl) :: dTs(ncat), dq(nilyr, ncat), ds(nilyr, ncat)
    integer :: n
    do n = 1, ncat
      dTs(n) = dtrc(nt_Tsfc, n)
      dq(:, n) = dtrc(nt_qice:nt_qice + nilyr - 1, n)
      ds(:, n) = dtrc(nt_sice:nt_sice + nilyr - 1, n)
    enddo
    call add_new_ice_tl(r, dt, da, dv, dTs, dq, ds)
    call lateral_melt_tl(r, da, dv, dvs)
    do n = 1, ncat
      dtrc(nt_Tsfc, n) = dTs(n)
      dtrc(nt_qice:nt_qice + nilyr - 1, n) = dq(:, n)
      dtrc(nt_sice:nt_sice + nilyr - 1, n) = ds(:, n)
    enddo
  end subroutine record_tl

  subroutine record_ad(r, dt, da, dv, dvs, dtrc)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(inout) :: da(:), dv(:), dvs(:), dtrc(:, :)
    real(dbl) :: dTs(ncat), dq(nilyr, ncat), ds(nilyr, ncat)
    integer :: n
    do n = 1, ncat
      dTs(n) = dtrc(nt_Tsfc, n)
      dq(:, n) = dtrc(nt_qice:nt_qice + nilyr - 1, n)
      ds(:, n) = dtrc(nt_sice:nt_sice + nilyr - 1, n)
    enddo
    call lateral_melt_tl(r, da, dv, dvs)       ! diagonal: its own adjoint
    call add_new_ice_ad(r, dt, da, dv, dTs, dq, ds)
    do n = 1, ncat
      dtrc(nt_Tsfc, n) = dTs(n)
      dtrc(nt_qice:nt_qice + nilyr - 1, n) = dq(:, n)
      dtrc(nt_sice:nt_sice + nilyr - 1, n) = ds(:, n)
    enddo
  end subroutine record_ad

  ! ---------------------------------------------------------------------------------------------
  ! lateral_melt: a, v, vs times (1 - rside); the tracers are per area or volume: unchanged
  subroutine lateral_melt_tl(r, da, dv, dvs)
    real(dbl), intent(in) :: r(:)
    real(dbl), intent(inout) :: da(:), dv(:), dvs(:)
    integer :: n
    real(dbl) :: f
    do n = 1, ncat
      f = 1 - r(orside + n)
      da(n) = da(n) * f
      dv(n) = dv(n) * f
      dvs(n) = dvs(n) * f
    enddo
  end subroutine lateral_melt_tl

  ! ---------------------------------------------------------------------------------------------
  ! add_new_ice (ktherm = 2, no FSD): the trajectory's values and switches


  subroutine ani_forward(r, dt, tr, v, q, s)
    real(dbl), intent(in) :: r(:), dt
    type(ani_traj), intent(out) :: tr
    ! the volumes and profiles after the surplus (input: the recorded ones)
    real(dbl), intent(out) :: v(ncat), q(nilyr, ncat), s(nilyr, ncat)
    real(dbl) :: Ti, fnew, x, vs_n, vold
    integer :: n
    do n = 1, ncat
      v(n) = r(ov + n)
      q(:, n) = r(oq + (n - 1) * nilyr + 1:oq + n * nilyr)
      s(:, n) = r(os + (n - 1) * nilyr + 1:os + n * nilyr)
    enddo
    tr%aice = r(oaice)
    tr%aice0 = r(oaice0)
    tr%open_pos = 1 - tr%aice > 0
    if (r(osss) > 2 * dSin0_frazil) then
      tr%Si0 = r(osss) - dSin0_frazil
    else
      tr%Si0 = r(osss)**2 / (4 * dSin0_frazil)
    endif
    Ti = min(liquidus_temperature_mush(tr%Si0 / phi_init), Tliquidus_max)
    tr%qi0 = icepack_enthalpy_mush(Ti, tr%Si0)
    fnew = max(r(ofrz), 0.0_dbl)
    tr%vi0 = -fnew * dt / tr%qi0
    if (ncat > 1) then
      tr%hi0max = hin_max1 * 0.9_dbl
    else
      tr%hi0max = bignum
    endif
    tr%active = tr%vi0 > 0
    if (.not. tr%active) return
    if (tr%aice0 > puny) then
      x = tr%vi0 / tr%aice0
      tr%bh = x > hfrazilmin
      tr%hi0new = max(x, hfrazilmin)
      if (tr%hi0new > tr%hi0max .and. tr%aice0 + puny < 1) then
        tr%icase = 2
        tr%hi0new = tr%hi0max
        tr%ai0new = tr%aice0
        tr%vsurp = tr%vi0 - tr%ai0new * tr%hi0new
        tr%hsurp = tr%vsurp / tr%aice
        tr%vin1 = tr%ai0new * tr%hi0new
      else
        tr%icase = 1
        tr%ai0new = tr%vi0 / tr%hi0new
        tr%vin1 = tr%vi0
      endif
    else
      tr%icase = 3
      tr%hsurp = tr%vi0 / tr%aice
      tr%vin1 = 0
    endif
    if (tr%hsurp > 0) then
      do n = 1, ncat
        vs_n = tr%hsurp * r(oa + n)
        vold = v(n)
        v(n) = vold + vs_n
        if (v(n) > 0) then
          call uvt(q(:, n), vold, v(n), tr%qi0)
          call uvt(s(:, n), vold, v(n), tr%Si0)
        endif
      enddo
    endif
    tr%cat1 = tr%ai0new > 0 .and. tr%vin1 > 0
    if (tr%cat1) then
      tr%area1 = r(oa + 1)
      tr%vice1 = v(1)
      tr%An = tr%area1 + tr%ai0new
      tr%Vn = tr%vice1 + tr%vin1
      tr%T1 = r(oT + 1)
      tr%Tp = (tr%T1 * tr%area1 + r(oTf) * tr%ai0new) / tr%An
      tr%tcap = .not. (tr%Tp < 0)
    endif
  end subroutine ani_forward

  subroutine add_new_ice_tl(r, dt, da, dv, dTs, dq, ds)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(inout) :: da(:), dv(:), dTs(:), dq(:, :), ds(:, :)
    type(ani_traj) :: tr
    real(dbl) :: v(ncat), q(nilyr, ncat), s(nilyr, ncat)
    real(dbl) :: daice, daice0, dhi0new, dai0new, dvsurp, dhsurp, dvin1, dvs_n, dvold
    real(dbl) :: qb(nilyr), sb(nilyr), vold, dAn, dVn
    integer :: n, k
    call ani_forward(r, dt, tr, v, q, s)
    if (.not. tr%active) return
    daice = sum(da)
    daice0 = 0
    if (tr%open_pos) daice0 = -daice
    dai0new = 0; dhsurp = 0; dvin1 = 0
    select case (tr%icase)
    case (2)
      dai0new = daice0
      if (.not. exact) dai0new = 0
      dvsurp = -tr%hi0max * dai0new
      dhsurp = dvsurp / tr%aice - tr%vsurp * daice / tr%aice**2
      dvin1 = tr%hi0max * dai0new
    case (1)
      dhi0new = 0
      if (tr%bh) dhi0new = -tr%vi0 / tr%aice0**2 * daice0
      dai0new = -tr%vi0 / tr%hi0new**2 * dhi0new
      if (.not. exact) dai0new = 0
    case (3)
      dhsurp = -tr%vi0 * daice / tr%aice**2
    end select
    ! the surplus over every category (the volumes before it: the recorded ones)
    if (tr%hsurp > 0) then
      do n = 1, ncat
        dvs_n = dhsurp * r(oa + n) + tr%hsurp * da(n)
        vold = r(ov + n)
        dvold = dv(n)
        dv(n) = dvold + dvs_n
        if (v(n) > 0) then
          qb = r(oq + (n - 1) * nilyr + 1:oq + n * nilyr)
          sb = r(os + (n - 1) * nilyr + 1:os + n * nilyr)
          if (exact) then
            call uvt_tl(qb, vold, v(n), tr%qi0, dq(:, n), dvold, dv(n))
            call uvt_tl(sb, vold, v(n), tr%Si0, ds(:, n), dvold, dv(n))
          else
            call uvt_tl(qb, vold, v(n), tr%qi0, dq(:, n), 0.0_dbl, 0.0_dbl)
            call uvt_tl(sb, vold, v(n), tr%Si0, ds(:, n), 0.0_dbl, 0.0_dbl)
          endif
        endif
      enddo
    endif
    ! the new ice in category 1
    if (tr%cat1) then
      dAn = da(1) + dai0new
      dVn = dv(1) + dvin1
      if (tr%tcap) then
        dTs(1) = 0
      else if (.not. exact) then
        dTs(1) = dTs(1) * tr%area1 / tr%An
      else
        dTs(1) = (dTs(1) * tr%area1 + tr%T1 * da(1) + r(oTf) * dai0new - tr%Tp * dAn) / tr%An
      endif
      if (tr%Vn > 0 .and. .not. exact) then
        dq(:, 1) = dq(:, 1) * tr%vice1 / tr%Vn
        ds(:, 1) = ds(:, 1) * tr%vice1 / tr%Vn
      else if (tr%Vn > 0) then
        do k = 1, nilyr
          dq(k, 1) = (dq(k, 1) * tr%vice1 + q(k, 1) * dv(1) + tr%qi0 * dvin1 &
                      - (q(k, 1) * tr%vice1 + tr%qi0 * tr%vin1) / tr%Vn * dVn) / tr%Vn
          ds(k, 1) = (ds(k, 1) * tr%vice1 + s(k, 1) * dv(1) + tr%Si0 * dvin1 &
                      - (s(k, 1) * tr%vice1 + tr%Si0 * tr%vin1) / tr%Vn * dVn) / tr%Vn
        enddo
      endif
      da(1) = dAn
      dv(1) = dVn
    endif
  end subroutine add_new_ice_tl

  subroutine add_new_ice_ad(r, dt, da, dv, dTs, dq, ds)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(inout) :: da(:), dv(:), dTs(:), dq(:, :), ds(:, :)
    type(ani_traj) :: tr
    real(dbl) :: v(ncat), q(nilyr, ncat), s(nilyr, ncat)
    real(dbl) :: adaice, adaice0, adhi0new, adai0new, advsurp, adhsurp, advin1, advs_n, advold
    real(dbl) :: adAn, adVn, adA1, adV1, g, qn, sn, ah1, ah2
    real(dbl) :: qb(nilyr), sb(nilyr), vold
    integer :: n, k
    call ani_forward(r, dt, tr, v, q, s)
    if (.not. tr%active) return
    adai0new = 0; adhsurp = 0; advin1 = 0
    ! the new ice in category 1
    if (tr%cat1) then
      adAn = da(1)
      adVn = dv(1)
      adA1 = 0
      adV1 = 0
      if (tr%Vn > 0 .and. .not. exact) then
        dq(:, 1) = dq(:, 1) * tr%vice1 / tr%Vn
        ds(:, 1) = ds(:, 1) * tr%vice1 / tr%Vn
      else if (tr%Vn > 0) then
        do k = 1, nilyr
          qn = (q(k, 1) * tr%vice1 + tr%qi0 * tr%vin1) / tr%Vn
          sn = (s(k, 1) * tr%vice1 + tr%Si0 * tr%vin1) / tr%Vn
          g = dq(k, 1) / tr%Vn
          dq(k, 1) = g * tr%vice1
          adV1 = adV1 + g * q(k, 1)
          advin1 = advin1 + g * tr%qi0
          adVn = adVn - g * qn
          g = ds(k, 1) / tr%Vn
          ds(k, 1) = g * tr%vice1
          adV1 = adV1 + g * s(k, 1)
          advin1 = advin1 + g * tr%Si0
          adVn = adVn - g * sn
        enddo
      endif
      if (tr%tcap) then
        dTs(1) = 0
      else if (.not. exact) then
        dTs(1) = dTs(1) * tr%area1 / tr%An
      else
        g = dTs(1) / tr%An
        dTs(1) = g * tr%area1
        adA1 = adA1 + g * tr%T1
        adai0new = adai0new + g * r(oTf)
        adAn = adAn - g * tr%Tp
      endif
      adA1 = adA1 + adAn
      adai0new = adai0new + adAn
      adV1 = adV1 + adVn
      advin1 = advin1 + adVn
      da(1) = adA1
      dv(1) = adV1
    endif
    ! the surplus over every category
    if (tr%hsurp > 0) then
      do n = ncat, 1, -1
        vold = r(ov + n)
        advold = 0
        advs_n = 0
        if (v(n) > 0) then
          qb = r(oq + (n - 1) * nilyr + 1:oq + n * nilyr)
          sb = r(os + (n - 1) * nilyr + 1:os + n * nilyr)
          ! dv(n) is the adjoint of the new volume; uvt_ad adds to it and to advold
          if (exact) then
            call uvt_ad(qb, vold, v(n), tr%qi0, dq(:, n), advold, dv(n))
            call uvt_ad(sb, vold, v(n), tr%Si0, ds(:, n), advold, dv(n))
          else
            ah1 = 0; ah2 = 0
            call uvt_ad(qb, vold, v(n), tr%qi0, dq(:, n), ah1, ah2)
            call uvt_ad(sb, vold, v(n), tr%Si0, ds(:, n), ah1, ah2)
          endif
        endif
        advold = advold + dv(n)
        advs_n = dv(n)
        adhsurp = adhsurp + advs_n * r(oa + n)
        da(n) = da(n) + advs_n * tr%hsurp
        dv(n) = advold
      enddo
    endif
    adaice = 0
    adaice0 = 0
    select case (tr%icase)
    case (2)
      advsurp = adhsurp / tr%aice
      adaice = adaice - adhsurp * tr%vsurp / tr%aice**2
      adai0new = adai0new - tr%hi0max * advsurp + tr%hi0max * advin1
      if (.not. exact) adai0new = 0
      adaice0 = adaice0 + adai0new
    case (1)
      if (.not. exact) adai0new = 0
      adhi0new = -tr%vi0 / tr%hi0new**2 * adai0new
      if (tr%bh) adaice0 = adaice0 - tr%vi0 / tr%aice0**2 * adhi0new
    case (3)
      adaice = adaice - tr%vi0 * adhsurp / tr%aice**2
    end select
    if (tr%open_pos) adaice = adaice - adaice0
    da(:) = da(:) + adaice
  end subroutine add_new_ice_ad

  ! ---------------------------------------------------------------------------------------------
  ! update_vertical_tracers (icepack_therm_itd): the profile trc of a column of thickness h1
  ! (any unit) with ice of tracer trc0 added at the bottom up to h2, remapped onto nilyr equal
  ! layers of h2. The overlaps are piecewise linear in h1 and h2: d(overlap) = c1 dh1 + c2 dh2,
  ! on the trajectory's branches of min and max.

  subroutine uvt(trc, h1, h2, trc0)
    real(dbl), intent(inout) :: trc(:)
    real(dbl), intent(in) :: h1, h2, trc0
    real(dbl) :: trc2(nilyr), ov, c1, c2, rn
    integer :: k1, k2
    rn = real(nilyr, dbl)
    do k2 = 1, nilyr
      trc2(k2) = 0
      do k1 = 1, nilyr
        call overlap(k1, k2, h1, h2, ov, c1, c2)
        trc2(k2) = trc2(k2) + ov * trc(k1)
      enddo
      call overlap(0, k2, h1, h2, ov, c1, c2)
      trc2(k2) = trc2(k2) + ov * trc0
      trc2(k2) = (rn * trc2(k2)) / h2
    enddo
    trc = trc2
  end subroutine uvt

  !> The overlap of old layer k1 (k1 = 0: the added ice, from h1 to h2) with new layer k2, and
  !> its derivatives c1 = d/dh1, c2 = d/dh2
  subroutine overlap(k1, k2, h1, h2, ov, c1, c2)
    integer, intent(in) :: k1, k2
    real(dbl), intent(in) :: h1, h2
    real(dbl), intent(out) :: ov, c1, c2
    real(dbl) :: z1a, z1b, z2a, z2b, rn, mn, mx, mn1, mn2, mx1, mx2
    rn = real(nilyr, dbl)
    z2a = ((k2 - 1) * h2) / rn
    z2b = (k2 * h2) / rn
    if (k1 == 0) then
      z1a = h1; z1b = h2
    else
      z1a = ((k1 - 1) * h1) / rn
      z1b = (k1 * h1) / rn
    endif
    ! derivatives of the bounds: z1a, z1b in h1 (or h1, h2 for the added ice); z2a, z2b in h2
    if (z1b < z2b) then
      mn = z1b
      if (k1 == 0) then
        mn1 = 0; mn2 = 1
      else
        mn1 = k1 / rn; mn2 = 0
      endif
    else
      mn = z2b; mn1 = 0; mn2 = k2 / rn
    endif
    if (z1a > z2a) then
      mx = z1a
      if (k1 == 0) then
        mx1 = 1; mx2 = 0
      else
        mx1 = (k1 - 1) / rn; mx2 = 0
      endif
    else
      mx = z2a; mx1 = 0; mx2 = (k2 - 1) / rn
    endif
    ov = mn - mx
    if (ov > 0) then
      c1 = mn1 - mx1
      c2 = mn2 - mx2
    else
      ov = 0; c1 = 0; c2 = 0
    endif
  end subroutine overlap

  !> TL: trc (the trajectory's profile before) and dtrc, dh1, dh2 -> dtrc after
  subroutine uvt_tl(trc, h1, h2, trc0, dtrc, dh1, dh2)
    real(dbl), intent(in) :: trc(:), h1, h2, trc0, dh1, dh2
    real(dbl), intent(inout) :: dtrc(:)
    real(dbl) :: out, dS, S, ov, c1, c2, rn, d2(nilyr)
    integer :: k1, k2
    rn = real(nilyr, dbl)
    do k2 = 1, nilyr
      S = 0; dS = 0
      do k1 = 0, nilyr
        call overlap(k1, k2, h1, h2, ov, c1, c2)
        if (k1 == 0) then
          S = S + ov * trc0
          dS = dS + (c1 * dh1 + c2 * dh2) * trc0
        else
          S = S + ov * trc(k1)
          dS = dS + (c1 * dh1 + c2 * dh2) * trc(k1) + ov * dtrc(k1)
        endif
      enddo
      out = rn * S / h2
      d2(k2) = rn * dS / h2 - out * dh2 / h2
    enddo
    dtrc(1:nilyr) = d2
  end subroutine uvt_tl

  !> Adjoint: atrc (after) -> atrc (before), adding to ah1, ah2
  subroutine uvt_ad(trc, h1, h2, trc0, atrc, ah1, ah2)
    real(dbl), intent(in) :: trc(:), h1, h2, trc0
    real(dbl), intent(inout) :: atrc(:), ah1, ah2
    real(dbl) :: out, S, aS, aov, ov, c1, c2, rn, a2(nilyr)
    integer :: k1, k2
    rn = real(nilyr, dbl)
    a2 = 0
    do k2 = 1, nilyr
      S = 0
      do k1 = 0, nilyr
        call overlap(k1, k2, h1, h2, ov, c1, c2)
        if (k1 == 0) then
          S = S + ov * trc0
        else
          S = S + ov * trc(k1)
        endif
      enddo
      out = rn * S / h2
      aS = rn * atrc(k2) / h2
      ah2 = ah2 - out * atrc(k2) / h2
      do k1 = 0, nilyr
        call overlap(k1, k2, h1, h2, ov, c1, c2)
        if (k1 == 0) then
          aov = trc0 * aS
        else
          aov = trc(k1) * aS
          a2(k1) = a2(k1) + ov * aS
        endif
        ah1 = ah1 + c1 * aov
        ah2 = ah2 + c2 * aov
      enddo
    enddo
    atrc(1:nilyr) = a2
  end subroutine uvt_ad

end module icemodel_icepack_tl
