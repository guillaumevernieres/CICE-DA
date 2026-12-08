!> Tangent linear and adjoint of Icepack's vertical thermodynamics of one category (thermo_vertical
!> with ktherm = 2, calc_Tsfc, no snow grain tracers): stage 2 of the column physics TL.
!>
!> thermo_dual is thermo_vertical rewritten line by line on the dual type (icepack_tl_dual.F90):
!> init_vertical_profile, temperature_changes_salinity (sw_redist, the heat conduction solve,
!> solve_salinity, flood_ice), thickness_changes and update_state_vthermo, every switch taken as
!> the trajectory took it. The state of a category is x = (a, v, vs, Tsf, qice(nilyr),
!> sice(nilyr), qsno(nslyr)).
!>
!> The heat conduction solve. Icepack's Picard iterations converge to the solution of the
!> discrete equations A(p) T = b(p, Tsf) with, when the surface is cold, the surface row
!> linearized about the converged Tsf (Newton): at convergence that row is fsurf(Tsf) =
!> fcondtop. The trajectory's solution is Icepack's own (temperature_changes_salinity run on
!> the recorded inputs, which also gives which surface condition held); the derivative is that
!> of one solve at the converged state with Tsf held in the Newton row, which is the derivative
!> of the fixed point (the terms in dTsf of that row cancel at convergence).
!>
!> Linearized with the rest: gravity drainage (the rapid mode's Darcy velocities and the slow
!> mode's desalination rate, explicit_flow_velocities) and flushing (flushing_velocity).
!> Held at the trajectory (forcing for the TL): the atmospheric and oceanic forcing, the
!> shortwave absorbed in each layer before sw_redist, the transfer coefficients of the
!> turbulent fluxes, the bottom heat flux fbot, and the ponds. The column physics TL also holds
!> the flushing velocity (thermo_set_hold; the unit tests keep its derivative): it is
!> proportional to the hydraulic head hin + hpond - hocn, which under a level pond on thin ice
!> is a difference of nearly equal heights (1e-7 m out of 0.07 m at 1/4 degree), so its
!> derivative holds only for increments that move the freeboard by much less than 1e-7 m. The
!> TL of the top-layer salinity grew by about 6 per substep through it.
module icemodel_icepack_tl_thermo

  use iso_c_binding
  use icepack_kinds, only: dbl_kind
  use icepack_parameters, only: puny, rhos, rhoi, rhow, cp_ice, cp_ocn, Lfresh, Lvap, hs_min, &
       ksno, sw_redist, sw_frac, sw_dtemp, phi_i_mushy, congel_freeze, Tffresh, emissivity, &
       stefan_boltzmann, qqqice, TTTice, bignum, pi, gravit, viscosity_dyn, rhofresh, &
       a_rapid_mode, Rac_rapid_mode, aspect_rapid_mode, dSdt_slow_mode, phi_c_slow_mode
  use icepack_tracers, only: tr_pond
  use icepack_mushy_physics, only: icepack_enthalpy_mush
  use icepack_therm_mushy, only: temperature_changes_salinity
  use icepack_therm_shared, only: dsurface_heat_flux_dTsf
  use icemodel_dual
  implicit none
  private

  integer, parameter :: dbl = dbl_kind

  public :: thermo_init, thermo_reclen, thermo_nstate, thermo_pack, thermo_tl, thermo_ad, &
            thermo_jac, thermo_set_hold, &
            thermo_forward

  integer :: nilyr = 0, nslyr = 0
  ! record: the state x (nstate), then apond, hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss,
  ! sst, lhcoef, shcoef, fswsfc, fswint, then Sswabs(nslyr), Iswabs(nilyr)
  integer :: nstate = 0, oq, os, oqs, of, oSsw, oIsw, reclen = 0
  integer, parameter :: f_apond = 1, f_hpond = 2, f_flw = 3, f_potT = 4, f_Qa = 5, f_rhoa = 6, &
       f_fsnow = 7, f_fbot = 8, f_Tbot = 9, f_sss = 10, f_sst = 11, f_lhcoef = 12, &
       f_shcoef = 13, f_fswsfc = 14, f_fswint = 15, nforce = 15

  ! icepack_mushy_physics' liquidus and conductivity constants
  real(dbl), parameter :: az1_liq = -18.48_dbl, bz1_liq = 0.0_dbl, az2_liq = -10.3085_dbl, &
       bz2_liq = 62.4_dbl, Tb_liq = -7.6362968855167352_dbl, Sb_liq = 123.66702800276086_dbl
  real(dbl), parameter :: az1p_liq = az1_liq / 1000.0_dbl, bz1p_liq = bz1_liq / 1000.0_dbl, &
       az2p_liq = az2_liq / 1000.0_dbl, bz2p_liq = bz2_liq / 1000.0_dbl
  real(dbl), parameter :: ki = 2.3_dbl, kb = 0.5375_dbl
  ! icepack_therm_mushy's drainage and flushing constants
  real(dbl), parameter :: kappal = 8.824e-8_dbl, fracmax = 0.2_dbl, zSin_min = 0.1_dbl, &
       safety_factor = 10.0_dbl, advection_limit = 0.005_dbl, phic = 0.05_dbl
  ! hold the flushing velocity at the trajectory (set by the column physics TL outside its exact
  ! mode; the unit tests keep the exact derivative)
  logical :: hold_flushing = .false.
  ! hold the ice density in flood_ice (thermo_jac's hold_density: the column physics TL in a
  ! category below its hold area; icb_thermo_set_hold_density for the tests)
  logical :: hold_density = .false.

contains

  subroutine thermo_init(nilyr_in, nslyr_in)
    integer, intent(in) :: nilyr_in, nslyr_in
    nilyr = nilyr_in; nslyr = nslyr_in
    nstate = 4 + 2 * nilyr + nslyr
    if (nstate > ndmax) stop 'icemodel_icepack_tl_thermo: too many layers for ndmax'
    oq = 4; os = oq + nilyr; oqs = os + nilyr; of = oqs + nslyr
    oSsw = of + nforce; oIsw = oSsw + nslyr
    reclen = oIsw + nilyr
  end subroutine thermo_init

  !> hold the flushing velocity at the trajectory (true) or keep its derivative (false)
  subroutine thermo_set_hold(flag)
    logical, intent(in) :: flag
    hold_flushing = flag
  end subroutine thermo_set_hold

  integer function thermo_reclen()
    thermo_reclen = reclen
  end function thermo_reclen

  integer function thermo_nstate()
    thermo_nstate = nstate
  end function thermo_nstate

  subroutine thermo_pack(r, aicen, vicen, vsnon, Tsf, zSin, zqin, zqsn, apond, hpond, flw, potT, &
                         Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef, fswsfc, fswint, &
                         Sswabs, Iswabs)
    real(dbl), intent(out) :: r(:)
    real(dbl), intent(in) :: aicen, vicen, vsnon, Tsf, zSin(:), zqin(:), zqsn(:)
    real(dbl), intent(in) :: apond, hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss
    real(dbl), intent(in) :: sst, lhcoef, shcoef, fswsfc, fswint, Sswabs(:), Iswabs(:)
    r(1) = aicen; r(2) = vicen; r(3) = vsnon; r(4) = Tsf
    r(oq + 1:oq + nilyr) = zqin(1:nilyr)
    r(os + 1:os + nilyr) = zSin(1:nilyr)
    r(oqs + 1:oqs + nslyr) = zqsn(1:nslyr)
    r(of + f_apond) = apond; r(of + f_hpond) = hpond; r(of + f_flw) = flw
    r(of + f_potT) = potT; r(of + f_Qa) = Qa; r(of + f_rhoa) = rhoa; r(of + f_fsnow) = fsnow
    r(of + f_fbot) = fbot; r(of + f_Tbot) = Tbot; r(of + f_sss) = sss; r(of + f_sst) = sst
    r(of + f_lhcoef) = lhcoef; r(of + f_shcoef) = shcoef; r(of + f_fswsfc) = fswsfc
    r(of + f_fswint) = fswint
    r(oSsw + 1:oSsw + nslyr) = Sswabs(1:nslyr)
    r(oIsw + 1:oIsw + nilyr) = Iswabs(1:nilyr)
  end subroutine thermo_pack

  !> The category's state after thermo_vertical, from the mirror (for the tests)
  subroutine thermo_forward(r, dt, x)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(out) :: x(:)
    type(dual) :: xd(nstate)
    integer :: nd0
    nd0 = nd
    nd = 1
    xd = cst(r(1:nstate))
    call thermo_dual(r, dt, xd)
    x(1:nstate) = value_of(xd)
    nd = nd0
  end subroutine thermo_forward

  !> dx <- L dx for one record (dx: the category's state increment)
  subroutine thermo_tl(r, dt, dx)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(inout) :: dx(:)
    type(dual) :: xd(nstate)
    integer :: i, nd0
    nd0 = nd
    nd = 1
    do i = 1, nstate
      xd(i) = cst(r(i))
      xd(i)%d(1) = dx(i)
    enddo
    call thermo_dual(r, dt, xd)
    do i = 1, nstate
      dx(i) = xd(i)%d(1)
    enddo
    nd = nd0
  end subroutine thermo_tl

  !> dy <- L' dy for one record: the Jacobian in one pass with nd = nstate, transposed
  subroutine thermo_ad(r, dt, dy)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(inout) :: dy(:)
    type(dual) :: xd(nstate)
    real(dbl) :: g(nstate)
    integer :: i, nd0
    nd0 = nd
    nd = nstate
    do i = 1, nstate
      xd(i) = seed(r(i), i)
    enddo
    call thermo_dual(r, dt, xd)
    g = 0
    do i = 1, nstate
      g(1:nstate) = g(1:nstate) + xd(i)%d(1:nstate) * dy(i)
    enddo
    dy(1:nstate) = g
    nd = nd0
  end subroutine thermo_ad

  !> The record's Jacobian: jac(i, j) = d(output i) / d(input j)
  !> held: hold the ice density of flood_ice (see the column physics TL's thermodynamics hold)
  subroutine thermo_jac(r, dt, jac, held)
    real(dbl), intent(in) :: r(:), dt
    real(dbl), intent(out) :: jac(:, :)
    logical, intent(in), optional :: held
    type(dual) :: xd(nstate)
    integer :: i, nd0
    logical :: hd0
    hd0 = hold_density
    if (present(held)) hold_density = held
    nd0 = nd
    nd = nstate
    do i = 1, nstate
      xd(i) = seed(r(i), i)
    enddo
    call thermo_dual(r, dt, xd)
    do i = 1, nstate
      jac(i, 1:nstate) = xd(i)%d(1:nstate)
    enddo
    nd = nd0
    hold_density = hd0
  end subroutine thermo_jac

  ! ---------------------------------------------------------------------------------------------
  ! icepack_mushy_physics on duals

  function d_liquidus_brine_salinity(zTin) result(Sbr)
    type(dual), intent(in) :: zTin
    type(dual) :: Sbr
    real(dbl) :: J1, K1, L1, J2, K2, L2
    J1 = bz1_liq / az1_liq; K1 = 1.0_dbl / 1000.0_dbl; L1 = (1.0_dbl + bz1p_liq) / az1_liq
    J2 = bz2_liq / az2_liq; K2 = 1.0_dbl / 1000.0_dbl; L2 = (1.0_dbl + bz2p_liq) / az2_liq
    if (zTin > Tb_liq) then
      Sbr = (zTin + J1) / (K1 * zTin + L1)
    else
      Sbr = (zTin + J2) / (K2 * zTin + L2)
    endif
    if (.not. (zTin <= 0.0_dbl)) Sbr = cst(0.0_dbl)
  end function d_liquidus_brine_salinity

  function d_liquidus_temperature(Sbr) result(zTin)
    type(dual), intent(in) :: Sbr
    type(dual) :: zTin
    if (Sbr <= Sb_liq) then
      zTin = (Sbr / (az1_liq + (-az1p_liq) * Sbr)) + (-bz1_liq / az1_liq)
    else
      zTin = (Sbr / (az2_liq + (-az2p_liq) * Sbr)) + (-bz2_liq / az2_liq)
    endif
  end function d_liquidus_temperature

  function d_liquid_fraction(zTin, zSin) result(phi)
    type(dual), intent(in) :: zTin, zSin
    type(dual) :: phi, Sbr
    Sbr = max(d_liquidus_brine_salinity(zTin), puny)
    phi = zSin / max(Sbr, zSin)
  end function d_liquid_fraction

  function d_enthalpy_phi(zTin, phi) result(zqin)
    type(dual), intent(in) :: zTin, phi
    type(dual) :: zqin
    zqin = phi * (cp_ocn * rhow - cp_ice * rhoi) * zTin + rhoi * cp_ice * zTin &
           - (1.0_dbl - phi) * rhoi * Lfresh
  end function d_enthalpy_phi

  function d_temperature_phi(zqin, phi) result(zTin)
    type(dual), intent(in) :: zqin, phi
    type(dual) :: zTin
    zTin = (zqin + (1.0_dbl - phi) * rhoi * Lfresh) / &
           (phi * (cp_ocn * rhow - cp_ice * rhoi) + rhoi * cp_ice)
  end function d_temperature_phi

  function d_enthalpy_of_melting(zSin) result(qm)
    type(dual), intent(in) :: zSin
    type(dual) :: qm
    qm = cp_ocn * rhow * d_liquidus_temperature(zSin)
  end function d_enthalpy_of_melting

  function d_density_brine(Sbr) result(rho)
    type(dual), intent(in) :: Sbr
    type(dual) :: rho
    rho = 1000.3_dbl + 0.78237_dbl * Sbr + 2.8008e-4_dbl * Sbr**2
  end function d_density_brine

  function d_temperature_mush(zqin, zSin) result(zTin)
    type(dual), intent(in) :: zqin, zSin
    type(dual) :: zTin, q0, qb, A, B, C
    real(dbl) :: AS1, AC1, BS1, BC1, BQ1, CS1, CC1, CQ1, AS2, AC2, BS2, BC2, BQ2, CS2, CC2, CQ2
    real(dbl) :: D_liq, E_liq, F1, G1, H1, F2, G2, H2, I_liq
    AS1 = az1p_liq * (rhow * cp_ocn - rhoi * cp_ice)
    AC1 = rhoi * cp_ice * az1_liq
    BS1 = (1.0_dbl + bz1p_liq) * (rhow * cp_ocn - rhoi * cp_ice) + rhoi * Lfresh * az1p_liq
    BQ1 = -az1_liq
    BC1 = rhoi * cp_ice * bz1_liq - rhoi * Lfresh * az1_liq
    CS1 = rhoi * Lfresh * (1.0_dbl + bz1p_liq)
    CQ1 = -bz1_liq
    CC1 = -rhoi * Lfresh * bz1_liq
    AS2 = az2p_liq * (rhow * cp_ocn - rhoi * cp_ice)
    AC2 = rhoi * cp_ice * az2_liq
    BS2 = (1.0_dbl + bz2p_liq) * (rhow * cp_ocn - rhoi * cp_ice) + rhoi * Lfresh * az2p_liq
    BQ2 = -az2_liq
    BC2 = rhoi * cp_ice * bz2_liq - rhoi * Lfresh * az2_liq
    CS2 = rhoi * Lfresh * (1.0_dbl + bz2p_liq)
    CQ2 = -bz2_liq
    CC2 = -rhoi * Lfresh * bz2_liq
    D_liq = ((1.0_dbl + az1p_liq * Tb_liq + bz1p_liq) / (az1_liq * Tb_liq + bz1_liq)) &
          * ((cp_ocn * rhow - cp_ice * rhoi) * Tb_liq + Lfresh * rhoi)
    E_liq = cp_ice * rhoi * Tb_liq - Lfresh * rhoi
    F1 = (-1000.0_dbl * cp_ocn * rhow) / az1_liq
    G1 = -1000.0_dbl
    H1 = (-bz1_liq * cp_ocn * rhow) / az1_liq
    F2 = (-1000.0_dbl * cp_ocn * rhow) / az2_liq
    G2 = -1000.0_dbl
    H2 = (-bz2_liq * cp_ocn * rhow) / az2_liq
    I_liq = 1.0_dbl / (cp_ocn * rhow)
    if (zSin < Sb_liq) then
      q0 = (F1 * zSin) / (G1 + zSin) + H1
    else
      q0 = (F2 * zSin) / (G2 + zSin) + H2
    endif
    if (zqin > q0) then
      zTin = zqin * I_liq
      return
    endif
    qb = D_liq * zSin + E_liq
    if (zqin > qb) then
      A = AS1 * zSin + AC1
      B = BS1 * zSin + BQ1 * zqin + BC1
      C = CS1 * zSin + CQ1 * zqin + CC1
    else
      A = AS2 * zSin + AC2
      B = BS2 * zSin + BQ2 * zqin + BC2
      C = CS2 * zSin + CQ2 * zqin + CC2
    endif
    zTin = (-B + sqrt(max(B**2 - 4.0_dbl * A * C, puny))) / (2.0_dbl * A)
  end function d_temperature_mush

  ! ---------------------------------------------------------------------------------------------
  ! The category's thermodynamics on duals: x (nstate) in and out

  subroutine thermo_dual(r, dt, x)
    real(dbl), intent(in) :: r(:), dt
    type(dual), intent(inout) :: x(:)
    type(dual) :: aicen, vicen, vsnon, Tsf, zqin(nilyr), zSin(nilyr), zqsn(nslyr)
    type(dual) :: zTin(nilyr), zTsn(nslyr), hin, hsn, hilyr, hslyr, Tmlt
    type(dual) :: flatn, fsurfn, fcondtop, fcondbot
    real(dbl) :: apond, hpond, flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef
    real(dbl) :: rnslyr
    logical :: tice_high
    integer :: k
    apond = r(of + f_apond); hpond = r(of + f_hpond); flw = r(of + f_flw)
    potT = r(of + f_potT); Qa = r(of + f_Qa); rhoa = r(of + f_rhoa); fsnow = r(of + f_fsnow)
    fbot = r(of + f_fbot); Tbot = r(of + f_Tbot); sss = r(of + f_sss); sst = r(of + f_sst)
    lhcoef = r(of + f_lhcoef); shcoef = r(of + f_shcoef)
    aicen = x(1); vicen = x(2); vsnon = x(3); Tsf = x(4)
    zqin = x(oq + 1:oq + nilyr); zSin = x(os + 1:os + nilyr); zqsn = x(oqs + 1:oqs + nslyr)

    ! init_vertical_profile
    rnslyr = real(nslyr, dbl)
    hin = vicen / aicen
    hsn = vsnon / aicen
    hilyr = hin / real(nilyr, dbl)
    hslyr = hsn / rnslyr
    do k = 1, nslyr
      if (.not. (hslyr > hs_min / rnslyr)) zqsn(k) = cst(-rhos * Lfresh)
      zTsn(k) = (Lfresh + zqsn(k) / rhos) / cp_ice
    enddo
    do k = 1, nslyr
      if (zTsn(k) > 0.0_dbl) then
        zTsn(k) = cst(0.0_dbl)
        zqsn(k) = cst(-rhos * Lfresh)
      endif
    enddo
    tice_high = .false.
    do k = 1, nilyr
      Tmlt = d_liquidus_temperature(zSin(k))
      zTin(k) = d_temperature_mush(zqin(k), zSin(k))
      if (zTin(k) > Tmlt) tice_high = .true.
      if (tice_high) then
        zqin(k) = d_enthalpy_of_melting(zSin(k)) - 1.0_dbl
        zTin(k) = d_temperature_mush(zqin(k), zSin(k))
      endif
    enddo

    call tcs_dual(r, dt, apond, hpond, flw, potT, Qa, rhoa, lhcoef, shcoef, Tbot, sss, &
                  hilyr, hslyr, zqin, zTin, zqsn, zTsn, zSin, Tsf, flatn, fsurfn, fcondtop, &
                  fcondbot)

    call thickness_changes_dual(dt, hin, hilyr, hsn, hslyr, zqin, zqsn, fbot, Tbot, flatn, &
                                fsurfn, fcondtop, fcondbot, fsnow, zSin, sss, sst)

    ! update_state_vthermo
    if (hin <= 0.0_dbl) then
      aicen = cst(0.0_dbl)
      vicen = cst(0.0_dbl)
      vsnon = cst(0.0_dbl)
      Tsf = cst(Tbot)
      zqin = cst(0.0_dbl)
      zSin = cst(0.0_dbl)
      zqsn = cst(0.0_dbl)
    else
      vicen = aicen * hin
      vsnon = aicen * hsn
    endif
    x(1) = aicen; x(2) = vicen; x(3) = vsnon; x(4) = Tsf
    x(oq + 1:oq + nilyr) = zqin; x(os + 1:os + nilyr) = zSin; x(oqs + 1:oqs + nslyr) = zqsn
  end subroutine thermo_dual

  ! ---------------------------------------------------------------------------------------------
  ! temperature_changes_salinity

  subroutine tcs_dual(r, dt, apond, hpond, flw, potT, Qa, rhoa, lhcoef, shcoef, Tbot, sss, &
                      hilyr, hslyr, zqin, zTin, zqsn, zTsn, zSin, Tsf, flatn, fsurfn, fcondtop, &
                      fcondbot)
    real(dbl), intent(in) :: r(:), dt, apond, hpond, flw, potT, Qa, rhoa, lhcoef, shcoef, Tbot
    real(dbl), intent(in) :: sss
    type(dual), intent(inout) :: hilyr, hslyr, zqin(:), zTin(:), zqsn(:), zTsn(:), zSin(:), Tsf
    type(dual), intent(out) :: flatn, fsurfn, fcondtop, fcondbot
    ! the trajectory, from Icepack
    real(dbl) :: c_fswsfc, c_fswint, c_Sswabs(nslyr), c_Iswabs(nilyr), c_hilyr, c_hslyr
    real(dbl) :: c_apond, c_hpond, c_zqin(nilyr), c_zTin(nilyr), c_zqsn(nslyr), c_zTsn(nslyr)
    real(dbl) :: c_zSin(nilyr), c_Tsf, c_fsensn, c_flatn, c_flwoutn, c_fsurfn, c_fcondtop
    real(dbl) :: c_fcondbot, c_fadvheat, c_snoice, c_smice(nslyr), c_smliq(nslyr)
    ! held
    type(dual) :: w, qd(0:nilyr), dSdt(nilyr)
    real(dbl) :: qocn, dF
    real(dbl) :: dflwoutn, dfsensn, dflatn
    type(dual) :: phi(nilyr), km(nilyr), Sbr(nilyr + 1), fswsfc, fswint, Iswabs(nilyr)
    type(dual) :: dswabs, Iswabs_tmp, Tmlt, ci, dt_rhoi_hlyr, hin, hsn, Tsfm
    type(dual) :: dxp(nilyr + nslyr + 1), kcstar(nilyr + nslyr + 1)
    type(dual) :: Ap(nilyr + nslyr + 1), As(nilyr + nslyr + 1), An(nilyr + nslyr + 1)
    type(dual) :: b(nilyr + nslyr + 1), T(nilyr + nslyr + 1), Tsfs, fsurf0, flwoutn, fsensn
    real(dbl) :: Sswabs(nslyr), Tv(nilyr + nslyr + 1)
    logical :: lsnow, lcold
    integer :: k, nyn

    fswsfc = cst(r(of + f_fswsfc)); fswint = cst(r(of + f_fswint))
    Sswabs = r(oSsw + 1:oSsw + nslyr)
    Iswabs = cst(r(oIsw + 1:oIsw + nilyr))

    ! Icepack's solution on the trajectory (copies: the routine changes its arguments)
    c_fswsfc = fswsfc%v; c_fswint = fswint%v; c_Sswabs = Sswabs; c_Iswabs = value_of(Iswabs)
    c_hilyr = hilyr%v; c_hslyr = hslyr%v; c_apond = apond; c_hpond = hpond
    c_zqin = value_of(zqin); c_zTin = value_of(zTin); c_zqsn = value_of(zqsn)
    c_zTsn = value_of(zTsn); c_zSin = value_of(zSin); c_Tsf = Tsf%v
    c_fsensn = 0; c_flatn = 0; c_flwoutn = 0; c_fsurfn = 0; c_fcondtop = 0; c_fcondbot = 0
    c_smice = 0; c_smliq = 0
    call temperature_changes_salinity(dt, rhoa, flw, potT, Qa, shcoef, lhcoef, c_fswsfc, &
         c_fswint, c_Sswabs, c_Iswabs, c_hilyr, c_hslyr, c_apond, c_hpond, c_zqin, c_zTin, &
         c_zqsn, c_zTsn, c_zSin, c_Tsf, Tbot, sss, c_fsensn, c_flatn, c_flwoutn, c_fsurfn, &
         c_fcondtop, c_fcondbot, c_fadvheat, c_snoice, c_smice, c_smliq)

    lsnow = hslyr > hs_min / real(nslyr, dbl)
    hin = hilyr * real(nilyr, dbl)
    qocn = cp_ocn * rhow * Tbot
    if (lsnow) then
      hsn = hslyr * real(nslyr, dbl)
    else
      hsn = cst(0.0_dbl)
    endif
    do k = 1, nilyr
      phi(k) = d_liquid_fraction(d_temperature_mush(zqin(k), zSin(k)), zSin(k))
    enddo
    call flushing(zTin, phi, hin, hsn, hilyr, hpond, apond, dt, w)
    call flow_velocities(zSin, zTin, Tsf, Tbot, qd, dSdt, dt, sss, hilyr, hin)
    if (hold_flushing) w = cst(w%v)
    do k = 1, nilyr
      km(k) = phi(k) * (kb - ki) + ki
    enddo
    ! sw_redist
    dswabs = cst(0.0_dbl)
    if (sw_redist) then
      dt_rhoi_hlyr = dt / (rhoi * hilyr)
      do k = 1, nilyr
        Iswabs_tmp = cst(0.0_dbl)
        Tmlt = d_liquidus_temperature(zSin(k))
        if (zTin(k) <= Tmlt - sw_dtemp) then
          ci = cp_ice - Lfresh * Tmlt / (zTin(k)**2)
          Iswabs_tmp = min(Iswabs(k), sw_frac * (Tmlt - zTin(k)) * ci / dt_rhoi_hlyr)
        endif
        if (Iswabs_tmp < puny) Iswabs_tmp = cst(0.0_dbl)
        dswabs = dswabs + min(Iswabs(k) - Iswabs_tmp, fswint)
        Iswabs(k) = Iswabs_tmp
      enddo
    endif
    if (.not. lsnow) dswabs = dswabs + sum(Sswabs)
    fswsfc = fswsfc + dswabs
    fswint = fswint - dswabs

    ! the solve at the converged state. A melting surface sits at 0 under snow, and at the top
    ! layer's liquidus temperature (of the salinity before this step) on bare ice
    if (lsnow) then
      Tsfm = cst(0.0_dbl)
    else
      Tsfm = d_liquidus_temperature(zSin(1))
    endif
    lcold = c_Tsf /= Tsfm%v
    if (lcold) then
      Tsfs = cst(c_Tsf)
      call d_surface_heat_flux(Tsfs, fswsfc, rhoa, flw, potT, Qa, shcoef, lhcoef, flwoutn, &
                               fsensn, flatn, fsurf0)
      call dsurface_heat_flux_dTsf(c_Tsf, rhoa, shcoef, lhcoef, dF, dflwoutn, dfsensn, dflatn)
    else
      Tsfs = Tsfm
      fsurf0 = cst(0.0_dbl)
      dF = 0
    endif
    call intercell(lsnow, hilyr, hslyr, km, dxp, kcstar)
    call matrix(lsnow, lcold, Tsfs, Tbot, zqin, zqsn, qocn, phi, qd, w, hilyr, hslyr, dxp, &
                kcstar, Iswabs, Sswabs, fsurf0, dF, dt, Ap, As, An, b, nyn)
    call d_tdma(An(1:nyn), Ap(1:nyn), As(1:nyn), b(1:nyn), T(1:nyn), nyn)
    ! values: Icepack's converged ones
    if (lsnow .and. lcold) then
      Tv(1) = c_Tsf; Tv(2:nslyr + 1) = c_zTsn; Tv(nslyr + 2:nslyr + nilyr + 1) = c_zTin
    else if (lsnow) then
      Tv(1:nslyr) = c_zTsn; Tv(nslyr + 1:nslyr + nilyr) = c_zTin
    else if (lcold) then
      Tv(1) = c_Tsf; Tv(2:nilyr + 1) = c_zTin
    else
      Tv(1:nilyr) = c_zTin
    endif
    T(1:nyn)%v = Tv(1:nyn)
    ! update_temperatures
    if (lsnow) then
      if (lcold) then
        Tsf = T(1)
        zTsn = T(2:nslyr + 1)
        zTin = T(nslyr + 2:nslyr + nilyr + 1)
      else
        Tsf = cst(0.0_dbl)
        zTsn = T(1:nslyr)
        zTin = T(nslyr + 1:nslyr + nilyr)
      endif
    else
      if (lcold) then
        Tsf = T(1)
        zTin = T(2:nilyr + 1)
      else
        Tsf = Tsfm
        zTin = T(1:nilyr)
      endif
    endif
    ! picard_final and the conductive fluxes
    do k = 1, nilyr
      zqin(k) = d_enthalpy_phi(zTin(k), phi(k))
    enddo
    if (lsnow) then
      do k = 1, nslyr
        zqsn(k) = -rhos * (-cp_ice * zTsn(k) + Lfresh)
      enddo
    endif
    fcondbot = 2.0_dbl * km(nilyr) * ((zTin(nilyr) - Tbot) / hilyr)
    if (lsnow) then
      fcondtop = 2.0_dbl * ksno * ((Tsf - zTsn(1)) / hslyr)
    else
      fcondtop = 2.0_dbl * km(1) * ((Tsf - zTin(1)) / hilyr)
    endif
    ! picard_updates and solve_salinity
    do k = 1, nilyr
      Sbr(k) = d_liquidus_brine_salinity(zTin(k))
    enddo
    call salinity(zSin, Sbr, sss, qd, dSdt, w, hilyr, dt)
    call d_surface_heat_flux(Tsf, fswsfc, rhoa, flw, potT, Qa, shcoef, lhcoef, flwoutn, &
                             fsensn, flatn, fsurfn)
    ! after the solver
    if (lsnow) then
      do k = 1, nslyr
        zTsn(k) = (1.0_dbl / (rhos * cp_ice)) * zqsn(k) + Lfresh / cp_ice
      enddo
    endif
    do k = 1, nilyr
      zTin(k) = d_temperature_phi(zqin(k), phi(k))
      Sbr(k) = d_liquidus_brine_salinity(zTin(k))
    enddo
    call flood(hsn, hin, hslyr, hilyr, zqsn, zqin, phi, zSin, Sbr, sss, qocn)
  end subroutine tcs_dual

  subroutine d_surface_heat_flux(Tsf, fswsfc, rhoa, flw, potT, Qa, shcoef, lhcoef, flwoutn, &
                                 fsensn, flatn, fsurfn)
    type(dual), intent(in) :: Tsf, fswsfc
    real(dbl), intent(in) :: rhoa, flw, potT, Qa, shcoef, lhcoef
    type(dual), intent(out) :: flwoutn, fsensn, flatn, fsurfn
    type(dual) :: TsfK, qsat, Qsfc
    TsfK = Tsf + Tffresh
    qsat = qqqice * exp(-TTTice * (1.0_dbl / TsfK))
    Qsfc = qsat / rhoa
    flwoutn = -emissivity * stefan_boltzmann * TsfK**4
    fsensn = shcoef * (potT - TsfK)
    flatn = lhcoef * (Qa - Qsfc)
    fsurfn = fswsfc + emissivity * flw + flwoutn + fsensn + flatn
  end subroutine d_surface_heat_flux

  subroutine intercell(lsnow, hilyr, hslyr, km, dxp, kcstar)
    logical, intent(in) :: lsnow
    type(dual), intent(in) :: hilyr, hslyr, km(:)
    type(dual), intent(out) :: dxp(:), kcstar(:)
    type(dual) :: fe
    integer :: k, l
    if (lsnow) then
      dxp(1) = hslyr / 2.0_dbl
      do l = 2, nslyr
        dxp(l) = hslyr
      enddo
      dxp(nslyr + 1) = (hilyr + hslyr) / 2.0_dbl
      do l = nslyr + 2, nilyr + nslyr
        dxp(l) = hilyr
      enddo
      dxp(nilyr + nslyr + 1) = hilyr / 2.0_dbl
      kcstar(1) = cst(ksno)
      do l = 2, nslyr
        kcstar(l) = cst((2.0_dbl * ksno * ksno) / (ksno + ksno))
      enddo
      fe = hilyr / (hilyr + hslyr)
      kcstar(nslyr + 1) = 1.0_dbl / ((1.0_dbl - fe) / ksno + fe / km(1))
      do k = 2, nilyr
        l = k + nslyr
        kcstar(l) = (2.0_dbl * km(k) * km(k - 1)) / (km(k) + km(k - 1))
      enddo
      kcstar(nilyr + nslyr + 1) = km(nilyr)
    else
      dxp(1) = hilyr / 2.0_dbl
      do l = 2, nilyr
        dxp(l) = hilyr
      enddo
      dxp(nilyr + 1) = hilyr / 2.0_dbl
      do l = nilyr + 2, nilyr + nslyr + 1
        dxp(l) = cst(0.0_dbl)
      enddo
      kcstar(1) = km(1)
      do k = 2, nilyr
        kcstar(k) = (2.0_dbl * km(k) * km(k - 1)) / (km(k) + km(k - 1))
      enddo
      kcstar(nilyr + 1) = km(nilyr)
      do l = nilyr + 2, nilyr + nslyr + 1
        kcstar(l) = cst(0.0_dbl)
      enddo
    endif
  end subroutine intercell

  !> matrix_elements_{snow,nosnow}_{cold,melt} (qpond = 0, the brine enthalpy at 0 C)
  subroutine matrix(lsnow, lcold, Tsf, Tbot, zqin0, zqsn0, qocn, phi, q, w, hilyr, hslyr, dxp, &
                    kcstar, Iswabs, Sswabs, fsurfn, dfsurfn_dTsf, dt, Ap, As, An, b, nyn)
    logical, intent(in) :: lsnow, lcold
    type(dual), intent(in) :: Tsf, zqin0(:), zqsn0(:), phi(:), hilyr, hslyr, dxp(:), kcstar(:)
    type(dual), intent(in) :: Iswabs(:), fsurfn, q(0:), w
    real(dbl), intent(in) :: Tbot, qocn, Sswabs(:), dfsurfn_dTsf, dt
    type(dual), intent(out) :: Ap(:), As(:), An(:), b(:)
    integer, intent(out) :: nyn
    real(dbl), parameter :: qpond = 0
    integer :: k, l, m, o, lt
    ! offsets: o = rows before the ice; lt = 1 if the surface temperature is a row
    lt = 0
    if (lcold) lt = 1
    if (lsnow) then
      o = nslyr + lt
    else
      o = lt
    endif
    if (lcold) then
      Ap(1) = dfsurfn_dTsf - kcstar(1) / dxp(1)
      As(1) = kcstar(1) / dxp(1)
      An(1) = cst(0.0_dbl)
      b(1) = dfsurfn_dTsf * Tsf - fsurfn
    endif
    if (lsnow) then
      do k = 1, nslyr
        l = k + lt
        m = k
        Ap(l) = ((rhos * cp_ice) / dt) * hslyr + kcstar(m + 1) / dxp(m + 1) + kcstar(m) / dxp(m)
        As(l) = -kcstar(m + 1) / dxp(m + 1)
        if (k == 1 .and. .not. lcold) then
          An(l) = cst(0.0_dbl)
          b(l) = ((rhos * Lfresh + zqsn0(k)) / dt) * hslyr + Sswabs(k) + &
                 (kcstar(m) * Tsf) / dxp(m)
        else
          An(l) = -kcstar(m) / dxp(m)
          b(l) = ((rhos * Lfresh + zqsn0(k)) / dt) * hslyr + Sswabs(k)
        endif
      enddo
    endif
    do k = 1, nilyr
      l = k + o
      if (lsnow) then
        m = k + nslyr
      else
        m = k
      endif
      Ap(l) = ((phi(k) * (cp_ocn * rhow - cp_ice * rhoi) + rhoi * cp_ice) / dt) * hilyr + &
              kcstar(m + 1) / dxp(m + 1) + kcstar(m) / dxp(m) + &
              q(k) * cp_ocn * rhow + w * cp_ocn * rhow
      if (k < nilyr) then
        As(l) = -kcstar(m + 1) / dxp(m + 1) - q(k) * cp_ocn * rhow
      else
        As(l) = cst(0.0_dbl)
      endif
      b(l) = (((1.0_dbl - phi(k)) * rhoi * Lfresh + zqin0(k)) / dt) * hilyr + Iswabs(k)
      if (k == 1) then
        if (lsnow) then
          An(l) = -kcstar(m) / dxp(m)
          b(l) = b(l) + w * qpond
        else if (lcold) then
          An(l) = -kcstar(m) / dxp(m)
          b(l) = b(l) + w * qpond
        else
          An(l) = cst(0.0_dbl)
          b(l) = b(l) + (kcstar(m) / dxp(m)) * Tsf + w * qpond
        endif
      else
        An(l) = -kcstar(m) / dxp(m) - w * cp_ocn * rhow
      endif
      if (k == nilyr) b(l) = b(l) + (kcstar(m + 1) * Tbot) / dxp(m + 1) + q(k) * qocn
    enddo
    nyn = nilyr + o
  end subroutine matrix

  subroutine d_tdma(a, b, c, d, x, n)
    integer, intent(in) :: n
    type(dual), intent(in) :: a(n), b(n), c(n), d(n)
    type(dual), intent(out) :: x(n)
    type(dual) :: cp(n), dp(n)
    integer :: i
    cp(1) = c(1) / b(1)
    do i = 2, n - 1
      cp(i) = c(i) / (b(i) - cp(i - 1) * a(i))
    enddo
    dp(1) = d(1) / b(1)
    do i = 2, n
      dp(i) = (d(i) - dp(i - 1) * a(i)) / (b(i) - cp(i - 1) * a(i))
    enddo
    x(n) = dp(n)
    do i = n - 1, 1, -1
      x(i) = dp(i) - cp(i) * x(i + 1)
    enddo
  end subroutine d_tdma

  function d_permeability(phi) result(perm)
    type(dual), intent(in) :: phi
    type(dual) :: perm
    perm = 3.0e-8_dbl * max(phi - phic, 0.0_dbl)**3
  end function d_permeability

  !> explicit_flow_velocities: q(0:nilyr), dSdt(nilyr)
  subroutine flow_velocities(zSin, zTin, Tsf, Tbot, q, dSdt, dt, sss, hilyr, hin)
    type(dual), intent(in) :: zSin(:), zTin(:), Tsf, hilyr, hin
    real(dbl), intent(in) :: Tbot, dt, sss
    type(dual), intent(out) :: q(0:nilyr), dSdt(nilyr)
    type(dual) :: Sbr(nilyr + 1), phi(nilyr), rho(0:nilyr), perm_min, perm_harm, rho_sum
    type(dual) :: qlimit, z, perm, rho_pipe, drho, Ra, L, dx, dx2, Am, Bm, Bp, dS_guess, alpha
    real(dbl) :: rho_ocn, ra_constants, rn, Ap
    integer :: k
    do k = 1, nilyr
      Sbr(k) = d_liquidus_brine_salinity(zTin(k))
      phi(k) = d_liquid_fraction(zTin(k), zSin(k))
      rho(k) = d_density_brine(Sbr(k))
    enddo
    rho(0) = rho(1)
    Sbr(nilyr + 1) = cst(sss)
    rho_ocn = 1000.3_dbl + 0.78237_dbl * sss + 2.8008e-4_dbl * sss**2
    perm_min = cst(bignum)
    perm_harm = cst(0.0_dbl)
    rho_sum = cst(0.0_dbl)
    qlimit = (fracmax * hilyr) / dt
    q(0) = cst(0.0_dbl)
    ra_constants = gravit / (viscosity_dyn * kappal)
    do k = nilyr, 1, -1
      z = ((real(k, dbl) - 0.5_dbl) / real(nilyr, dbl)) * hin
      perm = d_permeability(phi(k))
      perm_min = min(perm_min, perm)
      perm_harm = perm_harm + (1.0_dbl / max(perm, 1.0e-30_dbl))
      rho_sum = rho_sum + rho(k)
      rho_pipe = 0.5_dbl * (rho(k) + rho(k - 1))
      drho = max(rho(k) - rho_ocn, 0.0_dbl)
      Ra = drho * (hin - z) * perm_min * ra_constants
      rn = real(nilyr - k + 1, dbl)
      L = rn * hilyr
      dx = L * 2.0_dbl * aspect_rapid_mode
      dx2 = dx**2
      Am = (dx2 * rn) / (viscosity_dyn * perm_harm)
      Bm = (-gravit * rho_sum) / rn
      Ap = (pi * a_rapid_mode**4) / (8.0_dbl * viscosity_dyn)
      Bp = -rho_pipe * gravit
      q(k) = max((Am / dx2) * ((-Ap * Bp - Am * Bm) / (Am + Ap) + Bm), 1.0e-30_dbl)
      q(k) = min(q(k) * (max(Ra - Rac_rapid_mode, 0.0_dbl) / (Ra + puny)), qlimit)
      dSdt(k) = dSdt_slow_mode * (max((zSin(k) - phi_c_slow_mode * Sbr(k)), 0.0_dbl) &
                * max((Tbot - Tsf), 0.0_dbl)) / (hin + 0.001_dbl)
      dSdt(k) = max(dSdt(k), (-zSin(k) * 0.5_dbl) / dt)
      dS_guess = (((q(k) * (Sbr(k + 1) - Sbr(k))) / hilyr + dSdt(k)) * dt) * safety_factor
      if (abs(dS_guess) < puny) then
        alpha = cst(1.0_dbl)
      else
        alpha = (zSin_min - zSin(k)) / dS_guess
      endif
      if (alpha < 0.0_dbl .or. alpha > 1.0_dbl) alpha = cst(1.0_dbl)
      q(k) = q(k) * alpha
      dSdt(k) = dSdt(k) * alpha
    enddo
  end subroutine flow_velocities

  !> flushing_velocity
  subroutine flushing(zTin, phi, hin, hsn, hilyr, hpond, apond, dt, w)
    type(dual), intent(in) :: zTin(:), phi(:), hin, hsn, hilyr
    real(dbl), intent(in) :: hpond, apond, dt
    type(dual), intent(out) :: w
    type(dual) :: perm, ice_mass, perm_harm, hocn, hbrine, phi_min, wlimit, dhhead
    real(dbl) :: w_down_max
    integer :: k
    w = cst(0.0_dbl)
    if (.not. tr_pond) return
    ice_mass = cst(0.0_dbl)
    perm_harm = cst(0.0_dbl)
    phi_min = cst(1.0_dbl)
    do k = 1, nilyr
      phi_min = min(phi_min, phi(k))
      perm = d_permeability(phi(k))
      ice_mass = ice_mass + phi(k) * d_density_brine(d_liquidus_brine_salinity(zTin(k))) + &
                 (1.0_dbl - phi(k)) * rhoi
      perm_harm = perm_harm + 1.0_dbl / (perm + 1e-30_dbl)
    enddo
    ice_mass = ice_mass * hilyr
    perm_harm = real(nilyr, dbl) / perm_harm
    hocn = (ice_mass + hpond * apond * rhofresh + hsn * rhos) / rhow
    hbrine = hin + hpond
    dhhead = max(hbrine - hocn, 0.0_dbl)
    w = (perm_harm * rhow * gravit * (dhhead / hin)) / viscosity_dyn
    w_down_max = (hpond * apond) / dt
    w = min(w, w_down_max)
    wlimit = (advection_limit * phi_min * hilyr) / dt
    if (abs(w) > puny) then
      w = w * max(min(abs(wlimit / w), 1.0_dbl), 0.0_dbl)
    else
      w = cst(0.0_dbl)
    endif
    w = max(w, 0.0_dbl)
  end subroutine flushing

  !> solve_salinity (Spond = 0)
  subroutine salinity(zSin, Sbr, sss, q, dSdt, w, hilyr, dt)
    type(dual), intent(inout) :: zSin(:)
    type(dual), intent(in) :: Sbr(:), hilyr, q(0:), dSdt(:), w
    real(dbl), intent(in) :: sss, dt
    real(dbl), parameter :: S_min = 0.01_dbl, Spond = 0
    integer :: k
    k = 1
    zSin(k) = zSin(k) + max(S_min - zSin(k), &
         ((q(k) * (Sbr(k + 1) - Sbr(k))) / hilyr + dSdt(k) + (w * (Spond - Sbr(k))) / hilyr) * dt)
    do k = 2, nilyr - 1
      zSin(k) = zSin(k) + max(S_min - zSin(k), &
           ((q(k) * (Sbr(k + 1) - Sbr(k))) / hilyr + dSdt(k) + &
            (w * (Sbr(k - 1) - Sbr(k))) / hilyr) * dt)
    enddo
    k = nilyr
    zSin(k) = zSin(k) + max(S_min - zSin(k), &
         ((q(k) * (sss - Sbr(k))) / hilyr + dSdt(k) + (w * (Sbr(k - 1) - Sbr(k))) / hilyr) * dt)
  end subroutine salinity

  !> flood_ice (no snow grain tracers)
  subroutine flood(hsn, hin, hslyr, hilyr, zqsn, zqin, phi, zSin, Sbr, sss, qocn)
    type(dual), intent(in) :: hsn, hin, Sbr(:)
    type(dual), intent(inout) :: hslyr, hilyr, zqsn(:), zqin(:), phi(:), zSin(:)
    real(dbl), intent(in) :: sss, qocn
    type(dual) :: ice_mass, ice_density, freeboard_density, dh, hin2, hsn2, hilyr2, hslyr2
    type(dual) :: zqsn_snowice, zqin_snowice
    real(dbl) :: rho_ocn, phi_snowice, rho_snowice, zSin_snowice
    integer :: k
    if (.not. (hsn > puny)) return
    rho_ocn = 1000.3_dbl + 0.78237_dbl * sss + 2.8008e-4_dbl * sss**2
    ice_mass = cst(0.0_dbl)
    do k = 1, nilyr
      ice_density = min(phi(k) * d_density_brine(Sbr(k)) + (1.0_dbl - phi(k)) * rhoi, rho_ocn)
      if (hold_density) ice_density = cst(ice_density%v)
      ice_mass = ice_mass + ice_density
    enddo
    ice_mass = ice_mass * hilyr
    freeboard_density = max(ice_mass + hsn * rhos - hin * rho_ocn, 0.0_dbl)
    if (.not. (freeboard_density > 0.0_dbl)) return
    phi_snowice = (1.0_dbl - rhos / rhoi)
    rho_snowice = phi_snowice * rho_ocn + (1.0_dbl - phi_snowice) * rhoi
    dh = freeboard_density / (rho_ocn - rho_snowice + rhos)
    dh = max(min(dh, hsn), 0.0_dbl)
    call snow_snowice(dh, hsn, zqsn, zqsn_snowice)
    hin2 = hin + dh
    hsn2 = hsn - dh
    hilyr2 = hin2 / real(nilyr, dbl)
    hslyr2 = hsn2 / real(nslyr, dbl)
    zSin_snowice = phi_snowice * sss
    zqin_snowice = phi_snowice * qocn + zqsn_snowice
    call tracers_snow(zqsn, hslyr, hslyr2)
    call tracers_ice(zqin, hilyr, hilyr2, hin, hin2, zqin_snowice)
    call tracers_ice(zSin, hilyr, hilyr2, hin, hin2, cst(zSin_snowice))
    call tracers_ice(phi, hilyr, hilyr2, hin, hin2, cst(phi_snowice))
    hilyr = hilyr2
    hslyr = hslyr2
  end subroutine flood

  subroutine snow_snowice(dh, hsn, zqsn, zqsn_snowice)
    type(dual), intent(in) :: dh, hsn, zqsn(:)
    type(dual), intent(out) :: zqsn_snowice
    type(dual) :: rnlyr
    integer :: nlyr, k
    zqsn_snowice = cst(0.0_dbl)
    if (hsn > puny) then
      rnlyr = (dh / hsn) * real(nslyr, dbl)
      nlyr = min(floor(rnlyr%v), nslyr - 1)
      do k = nslyr, nslyr - nlyr + 1, -1
        zqsn_snowice = zqsn_snowice + zqsn(k) / rnlyr
      enddo
      zqsn_snowice = zqsn_snowice + ((rnlyr - real(nlyr, dbl)) / rnlyr) * zqsn(nslyr - nlyr)
    endif
  end subroutine snow_snowice

  subroutine tracers_snow(trc, hlyr1, hlyr2)
    type(dual), intent(inout) :: trc(:)
    type(dual), intent(in) :: hlyr1, hlyr2
    type(dual) :: trc2(nslyr), z1a, z1b, z2a, z2b, ov
    integer :: k1, k2
    do k2 = 1, nslyr
      trc2(k2) = cst(0.0_dbl)
      z2a = real(k2 - 1, dbl) * hlyr2
      z2b = real(k2, dbl) * hlyr2
      do k1 = 1, nslyr
        z1a = real(k1 - 1, dbl) * hlyr1
        z1b = real(k1, dbl) * hlyr1
        ov = max(min(z1b, z2b) - max(z1a, z2a), 0.0_dbl)
        trc2(k2) = trc2(k2) + ov * trc(k1)
      enddo
      trc2(k2) = trc2(k2) / hlyr2
    enddo
    trc(1:nslyr) = trc2
  end subroutine tracers_snow

  subroutine tracers_ice(trc, hlyr1, hlyr2, h1, h2, trc0)
    type(dual), intent(inout) :: trc(:)
    type(dual), intent(in) :: hlyr1, hlyr2, h1, h2, trc0
    type(dual) :: trc2(nilyr), z1a, z1b, z2a, z2b, ov
    integer :: k1, k2
    do k2 = 1, nilyr
      trc2(k2) = cst(0.0_dbl)
      z2a = real(k2 - 1, dbl) * hlyr2
      z2b = real(k2, dbl) * hlyr2
      z1a = cst(0.0_dbl)
      z1b = h2 - h1
      ov = max(min(z1b, z2b) - max(z1a, z2a), 0.0_dbl)
      trc2(k2) = trc2(k2) + ov * trc0
      do k1 = 1, nilyr
        z1a = real(k1 - 1, dbl) * hlyr1 + h2 - h1
        z1b = real(k1, dbl) * hlyr1 + h2 - h1
        ov = max(min(z1b, z2b) - max(z1a, z2a), 0.0_dbl)
        trc2(k2) = trc2(k2) + ov * trc(k1)
      enddo
      trc2(k2) = trc2(k2) / hlyr2
    enddo
    trc(1:nilyr) = trc2
  end subroutine tracers_ice

  ! ---------------------------------------------------------------------------------------------
  ! thickness_changes (ktherm = 2, l_brine, no snow grain tracers)

  subroutine thickness_changes_dual(dt, hin, hilyr, hsn, hslyr, zqin, zqsn, fbot, Tbot, flatn, &
                                    fsurfn, fcondtopn, fcondbotn, fsnow, zSin, sss, sst)
    real(dbl), intent(in) :: dt, fbot, Tbot, fsnow, sss, sst
    type(dual), intent(inout) :: hin, hilyr, hsn, hslyr, zqin(:), zqsn(:), zSin(:)
    type(dual), intent(in) :: flatn, fsurfn, fcondtopn, fcondbotn
    type(dual) :: dzi(nilyr), dzs(nslyr), qmlt(nilyr), qm(nilyr), wk1, esub, econ, etop_mlt
    type(dual) :: ebot_mlt, ebot_gro, dhi, dhs, hstot, hqtot, qsub
    type(dual) :: zi1(nilyr + 1), zi2(nilyr + 1), zs1(nslyr + 1), zs2(nslyr + 1)
    real(dbl) :: qbotm, qbotw, qbotp, hsn_new, zqsnew
    integer :: k
    do k = 1, nilyr
      dzi(k) = hilyr
    enddo
    do k = 1, nslyr
      dzs(k) = hslyr
    enddo
    do k = 1, nilyr
      qmlt(k) = d_enthalpy_of_melting(zSin(k))
      qm(k) = zqin(k) - qmlt(k)
    enddo
    wk1 = -flatn * dt
    esub = max(wk1, 0.0_dbl)
    econ = min(wk1, 0.0_dbl)
    wk1 = (fsurfn - fcondtopn) * dt
    etop_mlt = max(wk1, 0.0_dbl)
    wk1 = (fcondbotn - fbot) * dt
    ebot_mlt = max(wk1, 0.0_dbl)
    ebot_gro = min(wk1, 0.0_dbl)
    ! condensation
    if (hsn > puny) then
      dhs = econ / (zqsn(1) - rhos * Lvap)
      dzs(1) = dzs(1) + dhs
    else
      dhi = econ / (qm(1) - rhoi * Lvap)
      dzi(1) = dzi(1) + dhi
    endif
    ! congelation
    if (trim(congel_freeze) == 'one-step') then
      qbotm = phi_i_mushy * (cp_ocn * rhow - cp_ice * rhoi) * Tbot + rhoi * cp_ice * Tbot &
              - (1.0_dbl - phi_i_mushy) * rhoi * Lfresh
      qbotw = cp_ocn * rhow * sst
      qbotp = qbotm - qbotw
      dhi = ebot_gro / qbotp
      hstot = dzi(nilyr) * zSin(nilyr) + dhi * sss * phi_i_mushy
      hqtot = dzi(nilyr) * zqin(nilyr) + dhi * qbotm
    else
      qbotm = icepack_enthalpy_mush(Tbot, sss)
      qbotp = -Lfresh * rhoi * (1.0_dbl - phi_i_mushy)
      dhi = ebot_gro / qbotp
      hstot = dzi(nilyr) * zSin(nilyr) + dhi * sss
      hqtot = dzi(nilyr) * zqin(nilyr) + dhi * qbotm
    endif
    dzi(nilyr) = dzi(nilyr) + dhi
    if (dzi(nilyr) > puny) then
      zqin(nilyr) = hqtot / dzi(nilyr)
      zSin(nilyr) = hstot / dzi(nilyr)
      qmlt(nilyr) = d_enthalpy_of_melting(zSin(nilyr))
      qm(nilyr) = zqin(nilyr) - qmlt(nilyr)
    endif
    ! top: snow
    do k = 1, nslyr
      if (zqsn(k) > -rhos * Lfresh) then
        dhs = max(-dzs(k), -((zqsn(k) + rhos * Lfresh) / (rhos * Lfresh)) * dzs(k))
        dzs(k) = dzs(k) + dhs
        zqsn(k) = cst(-rhos * Lfresh)
      endif
      qsub = zqsn(k) - rhos * Lvap
      dhs = max(-dzs(k), esub / qsub)
      dzs(k) = dzs(k) + dhs
      esub = esub - dhs * qsub
      esub = max(esub, 0.0_dbl)
      dhs = max(-dzs(k), etop_mlt / zqsn(k))
      dzs(k) = dzs(k) + dhs
      etop_mlt = etop_mlt - dhs * zqsn(k)
      etop_mlt = max(etop_mlt, 0.0_dbl)
    enddo
    ! top: ice
    do k = 1, nilyr
      qsub = qm(k) - rhoi * Lvap
      dhi = max(-dzi(k), esub / qsub)
      dzi(k) = dzi(k) + dhi
      esub = esub - dhi * qsub
      esub = max(esub, 0.0_dbl)
      if (qm(k) < 0.0_dbl) then
        dhi = max(-dzi(k), etop_mlt / qm(k))
      else
        qm(k) = cst(0.0_dbl)
        dhi = -dzi(k)
      endif
      dzi(k) = dzi(k) + dhi
      etop_mlt = max(etop_mlt - dhi * qm(k), 0.0_dbl)
    enddo
    ! bottom: ice, then snow
    do k = nilyr, 1, -1
      if (qm(k) < 0.0_dbl) then
        dhi = max(-dzi(k), ebot_mlt / qm(k))
      else
        qm(k) = cst(0.0_dbl)
        dhi = -dzi(k)
      endif
      dzi(k) = dzi(k) + dhi
      ebot_mlt = max(ebot_mlt - dhi * qm(k), 0.0_dbl)
    enddo
    do k = nslyr, 1, -1
      dhs = max(-dzs(k), ebot_mlt / zqsn(k))
      dzs(k) = dzs(k) + dhs
      ebot_mlt = ebot_mlt - dhs * zqsn(k)
      ebot_mlt = max(ebot_mlt, 0.0_dbl)
    enddo
    ! snowfall
    if (fsnow > 0.0_dbl) then
      hsn_new = fsnow / rhos * dt
      zqsnew = -rhos * Lfresh
      hstot = dzs(1) + hsn_new
      if (hstot > 0.0_dbl) then
        zqsn(1) = (dzs(1) * zqsn(1) + hsn_new * zqsnew) / hstot
        zqsn(1) = min(zqsn(1), zqsnew)
        dzs(1) = hstot
      endif
    endif
    ! new thicknesses and the remapping to equal layers
    hin = cst(0.0_dbl)
    hsn = cst(0.0_dbl)
    do k = 1, nilyr
      hin = hin + dzi(k)
    enddo
    do k = 1, nslyr
      hsn = hsn + dzs(k)
    enddo
    if (hin > 0.0_dbl) then
      hilyr = hin / real(nilyr, dbl)
    else
      hin = cst(0.0_dbl)
      hilyr = cst(0.0_dbl)
    endif
    if (hsn > 0.0_dbl) then
      hslyr = hsn / real(nslyr, dbl)
    else
      hsn = cst(0.0_dbl)
      hslyr = cst(0.0_dbl)
    endif
    zi1(1) = cst(0.0_dbl)
    zi1(1 + nilyr) = hin
    zi2(1) = cst(0.0_dbl)
    zi2(1 + nilyr) = hin
    do k = 1, nilyr - 1
      zi1(k + 1) = zi1(k) + dzi(k)
      zi2(k + 1) = zi2(k) + hilyr
    enddo
    call adjust(nilyr, zi1, zi2, hilyr, hin, zqin)
    call adjust(nilyr, zi1, zi2, hilyr, hin, zSin)
    if (nslyr > 1) then
      zs1(1) = cst(0.0_dbl)
      zs1(1 + nslyr) = hsn
      zs2(1) = cst(0.0_dbl)
      zs2(1 + nslyr) = hsn
      do k = 1, nslyr - 1
        zs1(k + 1) = zs1(k) + dzs(k)
        zs2(k + 1) = zs2(k) + hslyr
      enddo
      call adjust(nslyr, zs1, zs2, hslyr, hsn, zqsn)
    endif
    if (hsn <= puny .or. hin <= 0.0_dbl) then
      do k = 1, nslyr
        zqsn(k) = cst(-rhos * Lfresh)
      enddo
      hsn = cst(0.0_dbl)
      hslyr = cst(0.0_dbl)
    endif
  end subroutine thickness_changes_dual

  !> adjust_enthalpy
  subroutine adjust(nlyr, z1, z2, hlyr, hn, qn)
    integer, intent(in) :: nlyr
    type(dual), intent(in) :: z1(:), z2(:), hlyr, hn
    type(dual), intent(inout) :: qn(:)
    type(dual) :: hq(nlyr), hovlp, rhlyr, qtot
    integer :: k, k1, k2
    if (hn > puny) then
      rhlyr = 1.0_dbl / hlyr
      hq = cst(0.0_dbl)
      k1 = 1
      k2 = 1
      do while (k1 <= nlyr .and. k2 <= nlyr)
        hovlp = min(z1(k1 + 1), z2(k2 + 1)) - max(z1(k1), z2(k2))
        hovlp = max(hovlp, 0.0_dbl)
        hq(k2) = hq(k2) + hovlp * qn(k1)
        if (z1(k1 + 1) > z2(k2 + 1)) then
          k2 = k2 + 1
        else
          k1 = k1 + 1
        endif
      enddo
      do k = 1, nlyr
        qn(k) = hq(k) * rhlyr
      enddo
    else
      qtot = cst(0.0_dbl)
      do k = 1, nlyr
        qtot = qtot + qn(k) * (z1(k + 1) - z1(k))
      enddo
      if (hn > 0.0_dbl) then
        do k = 1, nlyr
          qn(k) = qtot / hn
        enddo
      else
        do k = 1, nlyr
          qn(k) = cst(0.0_dbl)
        enddo
      endif
    endif
  end subroutine adjust

  ! ---------------------------------------------------------------------------------------------
  ! For the tests (test/core/test_icepack_tl.cc)

  !> What the model's column initialization sets and thermo_vertical needs (l_brine)
  subroutine icb_thermo_test_init() bind(C, name='icb_thermo_test_init')
    use icepack_therm_shared, only: icepack_init_salinity
    real(dbl) :: sprofile(nilyr + 1)
    call icepack_init_salinity(sprofile=sprofile)
  end subroutine icb_thermo_test_init

  !> the tests: hold the ice density of flood_ice (1) or not (0, default)
  subroutine icb_thermo_set_hold_density(flag) bind(C, name='icb_thermo_set_hold_density')
    integer(c_int), value, intent(in) :: flag
    hold_density = flag /= 0
  end subroutine icb_thermo_set_hold_density

  integer(c_int) function icb_thermo_reclen() bind(C, name='icb_thermo_reclen')
    icb_thermo_reclen = reclen
  end function icb_thermo_reclen

  integer(c_int) function icb_thermo_nstate() bind(C, name='icb_thermo_nstate')
    icb_thermo_nstate = nstate
  end function icb_thermo_nstate

  !> A record from a category's state x (nstate) and forcing f (nforce, in the record's order),
  !> Sswabs (nslyr) and Iswabs (nilyr)
  subroutine icb_thermo_pack(x, f, Sswabs, Iswabs, r) bind(C, name='icb_thermo_pack')
    real(c_double), intent(in) :: x(*), f(*), Sswabs(*), Iswabs(*)
    real(c_double), intent(out) :: r(*)
    r(1:nstate) = x(1:nstate)
    r(of + 1:of + nforce) = f(1:nforce)
    r(oSsw + 1:oSsw + nslyr) = Sswabs(1:nslyr)
    r(oIsw + 1:oIsw + nilyr) = Iswabs(1:nilyr)
  end subroutine icb_thermo_pack

  !> Icepack's thermo_vertical on a record: the state after it (x, nstate); returns 1 if Icepack
  !> aborted
  integer(c_int) function icb_thermo_nl(r, dt, x) bind(C, name='icb_thermo_nl')
    use icepack_therm_vertical, only: thermo_vertical
    use icepack_warnings, only: icepack_warnings_aborted, icepack_warnings_flush, &
         icepack_warnings_clear, icepack_warnings_setabort
    real(c_double), intent(in) :: r(*)
    real(c_double), value, intent(in) :: dt
    real(c_double), intent(out) :: x(*)
    real(dbl) :: aicen, vicen, vsnon, Tsf, zSin(nilyr), zqin(nilyr), zqsn(nslyr), apond, hpond
    real(dbl) :: fpond, Tsnice, rsnw(nslyr), fswsfc, fswint, Sswabs(nslyr), Iswabs(nilyr)
    real(dbl) :: fsurfn, fcondtopn, fcondbotn, fsensn, flatn, flwoutn, evapn, evapsn, evapin
    real(dbl) :: freshn, fsaltn, fhocnn, meltt, melts, meltb, meltsliq, smice(nslyr)
    real(dbl) :: massice(nslyr), smliq(nslyr), massliq(nslyr), congel, snoice, mlt_onset
    real(dbl) :: frz_onset, dsnow
    aicen = r(1); vicen = r(2); vsnon = r(3); Tsf = r(4)
    zqin = r(oq + 1:oq + nilyr); zSin = r(os + 1:os + nilyr); zqsn = r(oqs + 1:oqs + nslyr)
    apond = r(of + f_apond); hpond = r(of + f_hpond)
    fswsfc = r(of + f_fswsfc); fswint = r(of + f_fswint)
    Sswabs = r(oSsw + 1:oSsw + nslyr); Iswabs = r(oIsw + 1:oIsw + nilyr)
    fpond = 0; Tsnice = 0; rsnw = 0; fsurfn = 0; fcondtopn = 0; fcondbotn = 0; fsensn = 0
    flatn = 0; meltt = 0; melts = 0; meltb = 0; meltsliq = 0; smice = 0; smliq = 0
    congel = 0; snoice = 0; mlt_onset = 0; frz_onset = 0; dsnow = 0
    call icepack_warnings_setabort(.false.)
    call icepack_warnings_clear()
    call thermo_vertical(dt=dt, aicen=aicen, vicen=vicen, vsnon=vsnon, Tsf=Tsf, zSin=zSin, &
         zqin=zqin, zqsn=zqsn, apond=apond, hpond=hpond, flw=r(of + f_flw), &
         potT=r(of + f_potT), Qa=r(of + f_Qa), rhoa=r(of + f_rhoa), fsnow=r(of + f_fsnow), &
         fpond=fpond, fbot=r(of + f_fbot), Tbot=r(of + f_Tbot), Tsnice=Tsnice, &
         sss=r(of + f_sss), sst=r(of + f_sst), rsnw=rsnw, lhcoef=r(of + f_lhcoef), &
         shcoef=r(of + f_shcoef), fswsfc=fswsfc, fswint=fswint, Sswabs=Sswabs, Iswabs=Iswabs, &
         fsurfn=fsurfn, fcondtopn=fcondtopn, fcondbotn=fcondbotn, fsensn=fsensn, flatn=flatn, &
         flwoutn=flwoutn, evapn=evapn, evapsn=evapsn, evapin=evapin, freshn=freshn, &
         fsaltn=fsaltn, fhocnn=fhocnn, frain=0.0_dbl, meltt=meltt, melts=melts, meltb=meltb, &
         meltsliq=meltsliq, smice=smice, massice=massice, smliq=smliq, massliq=massliq, &
         congel=congel, snoice=snoice, mlt_onset=mlt_onset, frz_onset=frz_onset, &
         yday=1.0_dbl, dsnow=dsnow)
    icb_thermo_nl = 0
    if (icepack_warnings_aborted()) then
      icb_thermo_nl = 1
      call icepack_warnings_flush(6)
      call icepack_warnings_clear()
      call icepack_warnings_setabort(.false.)
    endif
    x(1) = aicen; x(2) = vicen; x(3) = vsnon; x(4) = Tsf
    x(oq + 1:oq + nilyr) = zqin; x(os + 1:os + nilyr) = zSin; x(oqs + 1:oqs + nslyr) = zqsn
  end function icb_thermo_nl

  !> The mirror's state after thermo_vertical (its values: Icepack's to roundoff)
  subroutine icb_thermo_mirror(r, dt, x) bind(C, name='icb_thermo_mirror')
    real(c_double), intent(in) :: r(*)
    real(c_double), value, intent(in) :: dt
    real(c_double), intent(out) :: x(*)
    call thermo_forward(r(1:reclen), dt, x(1:nstate))
  end subroutine icb_thermo_mirror

  subroutine icb_thermo_tl(r, dt, adjoint, dx) bind(C, name='icb_thermo_tl')
    real(c_double), intent(in) :: r(*)
    real(c_double), value, intent(in) :: dt
    integer(c_int), value, intent(in) :: adjoint
    real(c_double), intent(inout) :: dx(*)
    if (adjoint == 0) then
      call thermo_tl(r(1:reclen), dt, dx(1:nstate))
    else
      call thermo_ad(r(1:reclen), dt, dx(1:nstate))
    endif
  end subroutine icb_thermo_tl

  !> Icepack's Picard tolerances (dTemp_errmax, ferrmax): tight for the finite differences
  subroutine icb_thermo_set_tolerances(dtemp, ferr) bind(C, name='icb_thermo_set_tolerances')
    use icepack_therm_mushy, only: dTemp_errmax
    use icepack_therm_shared, only: ferrmax
    real(c_double), value, intent(in) :: dtemp, ferr
    dTemp_errmax = dtemp
    ferrmax = ferr
  end subroutine icb_thermo_set_tolerances

end module icemodel_icepack_tl_thermo
