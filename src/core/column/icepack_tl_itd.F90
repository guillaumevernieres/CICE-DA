!> Tangent linear and adjoint of Icepack's linear remapping of the thickness distribution
!> (linear_itd, with fit_line and shift_ice, kitd = 1): stage 3 of the column physics TL.
!>
!> itd_dual is linear_itd rewritten line by line on the dual type (icepack_tl_dual.F90), for the
!> TL variables of a column: per category x = (a, v, vs, Tsf, qice(nilyr), sice(nilyr),
!> qsno(nslyr)), then the areas and volumes before the vertical thermodynamics (aicen_init,
!> vicen_init) that give the growth rates. Every switch (remap_flag, the donor of each boundary,
!> the puny cut-offs, fit_line's thirds, the melt of thin ice, hi_min) is taken as the
!> trajectory took it. The other tracers are not TL variables and pass through.
!>
!> The TL and the adjoint apply the record's Jacobian, built in chunks of ndmax directions.
!>
!> Departures from the exact linearization (hold_area > 0; the column physics TL uses 0.05):
!>   - in a category whose area after the remapping is below hold_area, the tracers (Tsfc, qice,
!>     sice, qsno) keep the trajectory's weights, with no term in the area or volume increments.
!>     Those terms are (T_donor - T') d(daice)/a' and grow as 1/a' in a category the remapping
!>     (almost) empties or starts to fill. Likewise the snow enthalpy of a category whose snow
!>     volume after the remapping is below hold_area x 1 cm: it is weighted by the snow volume,
!>     and at 1/4 degree a category with 1e-10 m of snow per unit area took the snow of an
!>     emptying neighbour with a response of 3e5 (scaled), where Icepack's is at most 5;
!>   - a category whose area before or after the vertical thermodynamics is below hold_area
!>     keeps the trajectory's thicknesses (hicen_init, hicen, dhicen) in the remapping: its
!>     increments da, dv move across the boundaries in the trajectory's proportions. The
!>     derivative of the thickness, (dv - h da)/a, grows as 1/a: at 1/4 degree, a category of
!>     area 1e-11 whose thickness sits at a boundary gave entries of 1e12 (scaled), while
!>     Icepack moves at most that category's contents (its response falls as 1/step).
module icemodel_icepack_tl_itd

  use icepack_kinds, only: dbl_kind
  use icepack_parameters, only: puny, rhos, Lfresh, p333, p666, hi_min
  use icemodel_dual
  implicit none
  private

  integer, parameter :: dbl = dbl_kind

  public :: itd_set_thick_area, itd_init, itd_reclen, itd_nin, itd_nout, itd_pack, itd_tl, itd_ad, itd_forward

  integer :: ncat = 0, nilyr = 0, nslyr = 0, ns = 0, nin = 0, nout = 0, reclen = 0
  real(dbl), allocatable :: hin_max(:)   ! (0:ncat)
  real(dbl) :: thick_area = 0            ! itd_dual: the thickness hold's area (0: none)
  real(dbl) :: thick_hold = 5.0e-2_dbl   ! the thickness hold's area when holding
  real(dbl), parameter :: hs_hold = 0.01_dbl   ! snow hold: snow volume below hold_area * hs_hold

contains

  subroutine itd_init(ncat_in, nilyr_in, nslyr_in, hin_max_in)
    integer, intent(in) :: ncat_in, nilyr_in, nslyr_in
    real(dbl), intent(in) :: hin_max_in(0:)
    ncat = ncat_in; nilyr = nilyr_in; nslyr = nslyr_in
    ns = 4 + 2 * nilyr + nslyr
    nout = ncat * ns
    nin = nout + 2 * ncat
    reclen = nin + 1
    if (allocated(hin_max)) deallocate(hin_max)
    allocate(hin_max(0:ncat))
    hin_max = hin_max_in(0:ncat)
  end subroutine itd_init

  integer function itd_reclen()
    itd_reclen = reclen
  end function itd_reclen

  integer function itd_nin()
    itd_nin = nin
  end function itd_nin

  integer function itd_nout()
    itd_nout = nout
  end function itd_nout

  !> The record of a column: x (nin) as above, then Tf
  subroutine itd_pack(r, aicen_init, vicen_init, aicen, vicen, vsnon, Tsf, zqin, zSin, zqsn, Tf)
    real(dbl), intent(out) :: r(:)
    real(dbl), intent(in) :: aicen_init(:), vicen_init(:), aicen(:), vicen(:), vsnon(:), Tsf(:)
    real(dbl), intent(in) :: zqin(:, :), zSin(:, :), zqsn(:, :), Tf
    integer :: n, o
    do n = 1, ncat
      o = (n - 1) * ns
      r(o + 1) = aicen(n); r(o + 2) = vicen(n); r(o + 3) = vsnon(n); r(o + 4) = Tsf(n)
      r(o + 5:o + 4 + nilyr) = zqin(1:nilyr, n)
      r(o + 5 + nilyr:o + 4 + 2 * nilyr) = zSin(1:nilyr, n)
      r(o + 5 + 2 * nilyr:o + ns) = zqsn(1:nslyr, n)
    enddo
    r(nout + 1:nout + ncat) = aicen_init(1:ncat)
    r(nout + ncat + 1:nout + 2 * ncat) = vicen_init(1:ncat)
    r(reclen) = Tf
  end subroutine itd_pack

  !> The column's state after linear_itd, from the mirror (for the tests)
  subroutine itd_forward(r, y)
    real(dbl), intent(in) :: r(:)
    real(dbl), intent(out) :: y(:)
    type(dual), allocatable :: xd(:), yd(:)
    integer :: nd0
    nd0 = nd
    nd = 1
    allocate(xd(nin), yd(nout))
    xd = cst(r(1:nin))
    call itd_dual(r, xd, yd)
    y(1:nout) = value_of(yd)
    nd = nd0
  end subroutine itd_forward

  !> dy (nout) = L dx (nin)
  !> the area below which a category keeps its trajectory thicknesses (when holding)
  subroutine itd_set_thick_area(a)
    real(dbl), intent(in) :: a
    thick_hold = a
  end subroutine itd_set_thick_area

  subroutine itd_tl(r, dx, dy, hold_area)
    real(dbl), intent(in) :: r(:), dx(:), hold_area
    real(dbl), intent(out) :: dy(:)
    real(dbl), allocatable :: jac(:, :)
    allocate(jac(nout, nin))
    call itd_jac(r, hold_area, jac)
    dy(1:nout) = matmul(jac, dx(1:nin))
  end subroutine itd_tl

  !> dx (nin) = L' dy (nout)
  subroutine itd_ad(r, dy, dx, hold_area)
    real(dbl), intent(in) :: r(:), dy(:), hold_area
    real(dbl), intent(out) :: dx(:)
    real(dbl), allocatable :: jac(:, :)
    allocate(jac(nout, nin))
    call itd_jac(r, hold_area, jac)
    dx(1:nin) = matmul(dy(1:nout), jac)
  end subroutine itd_ad

  !> The record's Jacobian (nout, nin), in chunks of ndmax directions; in the held categories
  !> the tracers' rows without the area and volume columns. The TL and the adjoint both apply
  !> it: one transposes the other to roundoff.
  subroutine itd_jac(r, hold_area, jac)
    real(dbl), intent(in) :: r(:), hold_area
    real(dbl), intent(out) :: jac(:, :)
    type(dual), allocatable :: xd(:), yd(:)
    logical :: held(ncat)
    integer :: i, j, c0, n, nd0
    nd0 = nd
    allocate(xd(nin), yd(nout))
    do c0 = 0, nin - 1, ndmax
      nd = min(ndmax, nin - c0)
      do i = 1, nin
        if (i > c0 .and. i <= c0 + nd) then
          xd(i) = seed(r(i), i - c0)
        else
          xd(i) = cst(r(i))
        endif
      enddo
      thick_area = 0
      if (hold_area > 0) thick_area = thick_hold
      call itd_dual(r, xd, yd)
      thick_area = 0
      do j = 1, nd
        do i = 1, nout
          jac(i, c0 + j) = yd(i)%d(j)
        enddo
      enddo
    enddo
    call held_categories(yd, hold_area, held)
    do n = 1, ncat
      if (held(n)) then
        do j = 1, nin
          if (extensive(j)) jac((n - 1) * ns + 4:n * ns, j) = 0
        enddo
      else if (hold_area > 0 .and. yd((n - 1) * ns + 3)%v < hold_area * hs_hold) then
        ! almost no snow: the snow enthalpy keeps the trajectory's weights
        do j = 1, nin
          if (extensive(j)) jac((n - 1) * ns + 5 + 2 * nilyr:n * ns, j) = 0
        enddo
      endif
    enddo
    nd = nd0
  end subroutine itd_jac

  !> a, v, vs of a category, aicen_init and vicen_init
  logical function extensive(i)
    integer, intent(in) :: i
    if (i > nout) then
      extensive = .true.
    else
      extensive = mod(i - 1, ns) < 3
    endif
  end function extensive

  subroutine held_categories(yd, hold_area, held)
    type(dual), intent(in) :: yd(:)
    real(dbl), intent(in) :: hold_area
    logical, intent(out) :: held(:)
    integer :: n
    do n = 1, ncat
      held(n) = hold_area > 0 .and. yd((n - 1) * ns + 1)%v < hold_area
    enddo
  end subroutine held_categories

  ! ---------------------------------------------------------------------------------------------
  ! linear_itd on duals

  subroutine itd_dual(r, x, y)
    real(dbl), intent(in) :: r(:)
    type(dual), intent(in) :: x(:)
    type(dual), intent(out) :: y(:)
    type(dual) :: a(ncat), v(ncat), vs(ncat), Ts(ncat), q(nilyr, ncat), S(nilyr, ncat)
    type(dual) :: qs(nslyr, ncat), ai(ncat), vi(ncat)
    type(dual) :: hin(ncat), h(ncat), dh(ncat), hb(0:ncat), g0(ncat), g1(ncat), hL(ncat)
    type(dual) :: hR(ncat), daice(ncat), dvice(ncat)
    type(dual) :: slope, dh0, da0, damax, etamin, etamax, x1, x2, x3, wk1, wk2
    integer :: donor(ncat), n, nd_, o
    logical :: remap
    real(dbl) :: Tf

    do n = 1, ncat
      o = (n - 1) * ns
      a(n) = x(o + 1); v(n) = x(o + 2); vs(n) = x(o + 3); Ts(n) = x(o + 4)
      q(:, n) = x(o + 5:o + 4 + nilyr)
      S(:, n) = x(o + 5 + nilyr:o + 4 + 2 * nilyr)
      qs(:, n) = x(o + 5 + 2 * nilyr:o + ns)
      ai(n) = x(nout + n); vi(n) = x(nout + ncat + n)
    enddo
    Tf = r(reclen)

    ! thickness changes
    do n = 1, ncat
      if (ai(n) > puny) then
        hin(n) = vi(n) / ai(n)
      else
        hin(n) = cst(0.0_dbl)
      endif
      if (a(n) > puny) then
        h(n) = v(n) / a(n)
        dh(n) = h(n) - hin(n)
      else
        h(n) = cst(0.0_dbl)
        dh(n) = cst(0.0_dbl)
      endif
    enddo
    ! the thickness hold: a category with less area than thick_area, before or after the
    ! vertical thermodynamics, keeps the trajectory's thicknesses
    do n = 1, ncat
      if (thick_area > 0 .and. (a(n)%v < thick_area .or. ai(n)%v < thick_area)) then
        hin(n) = cst(hin(n)%v)
        h(n) = cst(h(n)%v)
        dh(n) = cst(dh(n)%v)
      endif
    enddo

    ! new category boundaries
    remap = .true.
    hb(0) = cst(hin_max(0))
    do n = 1, ncat - 1
      if (hin(n) > puny .and. hin(n + 1) > puny) then
        if ((hin(n + 1) - hin(n)) > 0.0_dbl) then
          slope = (dh(n + 1) - dh(n)) / (hin(n + 1) - hin(n))
          hb(n) = hin_max(n) + dh(n) + slope * (hin_max(n) - hin(n))
        else
          ! Icepack aborts
          hb(n) = cst(hin_max(n))
          remap = .false.
        endif
      else if (hin(n) > puny) then
        hb(n) = hin_max(n) + dh(n)
      else if (hin(n + 1) > puny) then
        hb(n) = hin_max(n) + dh(n + 1)
      else
        hb(n) = cst(hin_max(n))
      endif
      if (a(n) > puny .and. h(n) >= hb(n)) then
        remap = .false.
      else if (a(n + 1) > puny .and. h(n + 1) <= hb(n)) then
        remap = .false.
      endif
      if (hb(n) > hin_max(n + 1)) remap = .false.
      if (hb(n) < hin_max(n - 1)) remap = .false.
    enddo
    if (a(ncat) > puny) then
      hb(ncat) = 3.0_dbl * h(ncat) - 2.0_dbl * hb(ncat - 1)
    else
      hb(ncat) = cst(hin_max(ncat))
    endif
    hb(ncat) = max(hb(ncat), hin_max(ncat - 1))

    if (remap) then
      ! g(h) of category 1 at the start of the step, and the area of thin ice melted
      call fit_line(a(1), hin(1), hb(0), cst(hin_max(1)), g0(1), g1(1), hL(1), hR(1))
      if (a(1) > puny) then
        dh0 = dh(1)
        if (dh0 < 0.0_dbl) then
          dh0 = min(-dh0, hin_max(1))
          etamax = min(dh0, hR(1)) - hL(1)
          if (etamax > 0.0_dbl) then
            x1 = etamax
            x2 = 0.5_dbl * etamax * etamax
            da0 = g1(1) * x2 + g0(1) * x1
            damax = a(1) * (1.0_dbl - h(1) / hin(1))
            da0 = min(da0, damax)
            h(1) = h(1) * a(1) / (a(1) - da0)
            a(1) = a(1) - da0
          endif
        else
          hb(0) = min(dh0, hin_max(1))
        endif
      endif

      ! g(h) of each category, and the area and volume across each boundary
      do n = 1, ncat
        call fit_line(a(n), h(n), hb(n - 1), hb(n), g0(n), g1(n), hL(n), hR(n))
        donor(n) = 0
        daice(n) = cst(0.0_dbl)
        dvice(n) = cst(0.0_dbl)
      enddo
      do n = 1, ncat - 1
        if (hb(n) > hin_max(n)) then
          etamin = max(hin_max(n), hL(n)) - hL(n)
          etamax = min(hb(n), hR(n)) - hL(n)
          donor(n) = n
        else
          etamin = cst(0.0_dbl)
          etamax = min(hin_max(n), hR(n + 1)) - hL(n + 1)
          donor(n) = n + 1
        endif
        if (etamax > etamin) then
          x1 = etamax - etamin
          wk1 = etamin * etamin
          wk2 = etamax * etamax
          x2 = 0.5_dbl * (wk2 - wk1)
          wk1 = wk1 * etamin
          wk2 = wk2 * etamax
          x3 = p333 * (wk2 - wk1)
          nd_ = donor(n)
          daice(n) = g1(nd_) * x2 + g0(nd_) * x1
          dvice(n) = g1(nd_) * x3 + g0(nd_) * x2 + daice(n) * hL(nd_)
        endif
        nd_ = donor(n)
        if (daice(n) < a(nd_) * puny) then
          daice(n) = cst(0.0_dbl)
          dvice(n) = cst(0.0_dbl)
          donor(n) = 0
        endif
        if (dvice(n) < v(nd_) * puny) then
          daice(n) = cst(0.0_dbl)
          dvice(n) = cst(0.0_dbl)
          donor(n) = 0
        endif
        if (daice(n) > a(nd_) * (1.0_dbl - puny)) then
          daice(n) = a(nd_)
          dvice(n) = v(nd_)
        endif
        if (dvice(n) > v(nd_) * (1.0_dbl - puny)) then
          daice(n) = a(nd_)
          dvice(n) = v(nd_)
        endif
      enddo

      ! qsno negative definiteness, around shift_ice
      do n = 1, ncat
        qs(:, n) = qs(:, n) + rhos * Lfresh
      enddo
      call shift_ice(a, v, vs, Ts, q, S, qs, h, donor, daice, dvice, Tf)
      do n = 1, ncat
        qs(:, n) = qs(:, n) - rhos * Lfresh
      enddo

      ! hi_min
      if (hi_min > 0.0_dbl .and. a(1) > puny .and. h(1) < hi_min) then
        da0 = a(1) * (1.0_dbl - h(1) / hi_min)
        a(1) = a(1) - da0
        h(1) = cst(hi_min)
      endif
    endif

    do n = 1, ncat
      o = (n - 1) * ns
      y(o + 1) = a(n); y(o + 2) = v(n); y(o + 3) = vs(n); y(o + 4) = Ts(n)
      y(o + 5:o + 4 + nilyr) = q(:, n)
      y(o + 5 + nilyr:o + 4 + 2 * nilyr) = S(:, n)
      y(o + 5 + 2 * nilyr:o + ns) = qs(:, n)
    enddo
  end subroutine itd_dual

  subroutine fit_line(a, hice, hbL, hbR, g0, g1, hL, hR)
    type(dual), intent(in) :: a, hice, hbL, hbR
    type(dual), intent(out) :: g0, g1, hL, hR
    type(dual) :: h13, h23, dhr, wk1, wk2
    if (a > puny .and. (hbR - hbL) > puny) then
      hL = hbL
      hR = hbR
      h13 = p333 * (2.0_dbl * hL + hR)
      h23 = p333 * (hL + 2.0_dbl * hR)
      if (hice < h13) then
        hR = 3.0_dbl * hice - 2.0_dbl * hL
      else if (hice > h23) then
        hL = 3.0_dbl * hice - 2.0_dbl * hR
      endif
      dhr = 1.0_dbl / (hR - hL)
      wk1 = 6.0_dbl * a * dhr
      wk2 = (hice - hL) * dhr
      g0 = wk1 * (p666 - wk2)
      g1 = 2.0_dbl * dhr * wk1 * (wk2 - 0.5_dbl)
    else
      g0 = cst(0.0_dbl)
      g1 = cst(0.0_dbl)
      hL = cst(0.0_dbl)
      hR = cst(0.0_dbl)
    endif
  end subroutine fit_line

  !> shift_ice for the TL tracers: Tsfc (on area), qice and sice (on volume), qsno (on snow)
  subroutine shift_ice(a, v, vs, Ts, q, S, qs, h, donor, daice, dvice, Tf)
    type(dual), intent(inout) :: a(:), v(:), vs(:), Ts(:), q(:, :), S(:, :), qs(:, :), h(:)
    integer, intent(in) :: donor(:)
    type(dual), intent(inout) :: daice(:), dvice(:)
    real(dbl), intent(in) :: Tf
    type(dual) :: a0(ncat), vs0(ncat), aT(ncat), aq(nilyr, ncat), aS(nilyr, ncat)
    type(dual) :: aqs(nslyr, ncat), worka, dvsnow
    integer :: n, nd_, nr

    a0 = a
    vs0 = vs
    do n = 1, ncat
      aT(n) = Ts(n) * a(n)
      aq(:, n) = q(:, n) * v(n)
      aS(:, n) = S(:, n) * v(n)
      aqs(:, n) = qs(:, n) * vs(n)
    enddo

    ! daice, dvice within roundoff of their limits (out of range: Icepack aborts)
    do n = 1, ncat - 1
      if (donor(n) > 0) then
        nd_ = donor(n)
        if (daice(n) < 0.0_dbl) then
          if (daice(n) > -puny * a(nd_)) then
            daice(n) = cst(0.0_dbl)
            dvice(n) = cst(0.0_dbl)
          endif
        endif
        if (dvice(n) < 0.0_dbl) then
          if (dvice(n) > -puny * v(nd_)) then
            daice(n) = cst(0.0_dbl)
            dvice(n) = cst(0.0_dbl)
          endif
        endif
        if (daice(n) > a(nd_) * (1.0_dbl - puny)) then
          if (daice(n) < a(nd_) * (1.0_dbl + puny)) then
            daice(n) = a(nd_)
            dvice(n) = v(nd_)
          endif
        endif
        if (dvice(n) > v(nd_) * (1.0_dbl - puny)) then
          if (dvice(n) < v(nd_) * (1.0_dbl + puny)) then
            daice(n) = a(nd_)
            dvice(n) = v(nd_)
          endif
        endif
      endif
    enddo

    ! transfers
    do n = 1, ncat - 1
      if (daice(n) > 0.0_dbl) then
        nd_ = donor(n)
        if (nd_ == n) then
          nr = nd_ + 1
        else
          nr = n
        endif
        a(nd_) = a(nd_) - daice(n)
        a(nr) = a(nr) + daice(n)
        v(nd_) = v(nd_) - dvice(n)
        v(nr) = v(nr) + dvice(n)
        worka = daice(n) / a0(nd_)
        dvsnow = vs0(nd_) * worka
        vs(nd_) = vs(nd_) - dvsnow
        vs(nr) = vs(nr) + dvsnow
        aT(nd_) = aT(nd_) - Ts(nd_) * daice(n)
        aT(nr) = aT(nr) + Ts(nd_) * daice(n)
        aq(:, nd_) = aq(:, nd_) - q(:, nd_) * dvice(n)
        aq(:, nr) = aq(:, nr) + q(:, nd_) * dvice(n)
        aS(:, nd_) = aS(:, nd_) - S(:, nd_) * dvice(n)
        aS(:, nr) = aS(:, nr) + S(:, nd_) * dvice(n)
        aqs(:, nd_) = aqs(:, nd_) - qs(:, nd_) * dvsnow
        aqs(:, nr) = aqs(:, nr) + qs(:, nd_) * dvsnow
      endif
    enddo

    ! thicknesses and tracers (icepack_compute_tracers)
    do n = 1, ncat
      if (a(n) > puny) then
        h(n) = v(n) / a(n)
        Ts(n) = aT(n) / a(n)
      else
        h(n) = cst(0.0_dbl)
        Ts(n) = cst(Tf)
      endif
      if (v(n) > 0.0_dbl) then
        q(:, n) = aq(:, n) / v(n)
        S(:, n) = aS(:, n) / v(n)
      else
        q(:, n) = cst(0.0_dbl)
        S(:, n) = cst(0.0_dbl)
      endif
      if (vs(n) > 0.0_dbl) then
        qs(:, n) = aqs(:, n) / vs(n)
      else
        qs(:, n) = cst(0.0_dbl)
      endif
    enddo
  end subroutine shift_ice

end module icemodel_icepack_tl_itd
