!> C-interoperable bridge to the Icepack column physics, for a vector of independent columns.
!>
!> The bridge owns the column arrays (state, forcing, fluxes, radiation), laid out column-last
!> so that one column is contiguous: aicen(ncat, ncol), trcrn(ntrcr, ncat, ncol), ...
!> C++ reads and writes them through icb_array (a pointer and a shape by name).
!>
!> The call sequence of one time step follows the Icepack reference driver (icedrv_RunMod
!> ice_step and icedrv_step.F90): prep_radiation, step_therm1, step_therm2, aggregate, then
!> (after dynamics and transport on the C++ side) step_ridge, aggregate, step_radiation and
!> coupling_prep. Icepack itself (columnphysics/) is used unmodified.
!>
!> Parameters come from a CICE ice_in namelist: C++ parses the file and passes every key/value
!> pair to icb_set_param; unset parameters keep the CICE defaults set in icb_defaults.
module icemodel_icepack_bridge

  use iso_c_binding
  use icepack_intfc
  use icepack_orbital, only: compute_coszen
  use icepack_warnings, only: icepack_warnings_setabort
  ! the steps of icepack_step_therm2, run one by one (external/CMakeLists.txt makes them public)
  use icepack_therm_itd, only: linear_itd, add_new_ice, lateral_melt
  use icepack_itd, only: aggregate_area, cleanup_itd, reduce_area
  use icepack_parameters, only: ip_phi_init => phi_init, ip_dSin0_frazil => dSin0_frazil, &
       ip_ktherm => ktherm, ip_kitd => kitd
  use icemodel_icepack_tl, only: tl_init, tl_record, tl_end_substep, tl_set_column, &
       tl_record_itd
  implicit none
  private

  integer, parameter :: dbl = icepack_dbl_kind
  integer, parameter :: cl = icepack_char_len
  integer, parameter :: cll = icepack_char_len_long

  ! ---------------------------------------------------------------------------------------------
  ! Dimensions
  integer :: ncol = 0, ncat = 5, nilyr = 7, nslyr = 1, nblyr = 1, nfsd = 1
  integer :: n_aero = 0, n_iso = 0, n_algae = 0, n_zaero = 0
  integer :: ntrcr = 0, nbtrcr = 0, nbtrcr_sw = 0, max_ntrcr = 0
  integer :: nt_Tsfc, nt_qice, nt_qsno, nt_sice, nt_iage, nt_FY, nt_alvl, nt_vlvl
  integer :: nt_apnd, nt_hpnd, nt_ipnd, nt_smice, nt_smliq, nt_rhos, nt_rsnw, nt_fsd
  integer :: nt_isosno, nt_isoice, nt_aero

  ! ---------------------------------------------------------------------------------------------
  ! Namelist values (CICE ice_in), with CICE's defaults
  logical :: tr_iage, tr_FY, tr_lvl, tr_pond_lvl, tr_pond_topo, tr_pond_sealvl, tr_aero, tr_fsd
  logical :: tr_iso, tr_snow, tr_pond
  integer :: kitd, ktherm, kcatbound, kstrength, krdg_partic, krdg_redist, natmiter
  real(dbl) :: mu_rdg, Cf, hi_min, ksno, ahmax, albicev, albicei, albsnowv, albsnowi
  real(dbl) :: R_ice, R_pnd, R_snw, dT_mlt, rsnw_mlt, kalg, ustar_min, emissivity
  real(dbl) :: hs0, hs1, hp1, dpscale, rfracmin, rfracmax, pndaspect, apnd_sl
  real(dbl) :: a_rapid_mode, Rac_rapid_mode, aspect_rapid_mode, dSdt_slow_mode
  real(dbl) :: phi_c_slow_mode, phi_i_mushy, Tliquidus_max, floediam, hfrazilmin
  real(dbl) :: atmiter_conv, ice_ref_salinity, sw_frac, sw_dtemp
  real(dbl) :: rsnw_fall, rsnw_tmax, rhosnew, rhosmin, rhosmax, windmin, drhosdwind, snwlvlfac
  logical :: calc_Tsfc, calc_strair, formdrag, highfreq, update_ocn_f, conserv_check
  logical :: sw_redist, calc_dragio, use_smliq_pnd, snwgrain
  character(len=cl) :: shortwave, albedo_type, conduct, atmbndy, frzpnd, tfrz_option
  character(len=cl) :: fbot_xfer_type, cpl_frazil, congel_freeze, saltflux_option
  character(len=cl) :: snwredist, snw_aging_table, wave_spec_type

  ! ---------------------------------------------------------------------------------------------
  ! Tracer bookkeeping and ITD
  integer, allocatable :: trcr_depend(:), n_trcr_strata(:), nt_strata(:,:)
  real(dbl), allocatable :: trcr_base(:,:)
  real(dbl), allocatable :: hin_max(:)
  character(len=35), allocatable :: c_hi_range(:)

  ! ---------------------------------------------------------------------------------------------
  ! Column arrays (allocated by icb_allocate)
  ! grid
  real(dbl), allocatable, target :: tlat(:), tlon(:), tmaskr(:)
  logical, allocatable :: tmask(:), lmask_n(:), lmask_s(:)
  ! state
  real(dbl), allocatable, target :: aicen(:,:), vicen(:,:), vsnon(:,:), trcrn(:,:,:)
  real(dbl), allocatable, target :: aice(:), vice(:), vsno(:), aice0(:), trcr(:,:)
  real(dbl), allocatable, target :: aicen_init(:,:), vicen_init(:,:), vsnon_init(:,:)
  real(dbl), allocatable, target :: aice_init(:)
  ! atmosphere forcing
  real(dbl), allocatable, target :: zlvl(:), uatm(:), vatm(:), wind(:), potT(:), Tair(:)
  real(dbl), allocatable, target :: Qa(:), rhoa(:), frain(:), fsnow(:), flw(:)
  real(dbl), allocatable, target :: swvdr(:), swvdf(:), swidr(:), swidf(:), coszen(:)
  real(dbl), allocatable, target :: strax(:), stray(:)
  ! ocean forcing and ice velocity at T points
  real(dbl), allocatable, target :: sst(:), sss(:), Tf(:), frzmlt(:), frzmlt_init(:)
  real(dbl), allocatable, target :: strocnxT(:), strocnyT(:), uvelT(:), vvelT(:)
  real(dbl), allocatable, target :: salinz(:,:), Tmltz(:,:)
  ! fluxes and diagnostics of the thermodynamics
  real(dbl), allocatable, target :: strairxT(:), strairyT(:), fsurf(:), fcondtop(:)
  real(dbl), allocatable, target :: fcondbot(:), fsens(:), flat(:), fswabs(:), flwout(:)
  real(dbl), allocatable, target :: evap(:), evaps(:), evapi(:), fresh(:), fsalt(:)
  real(dbl), allocatable, target :: fhocn(:), fswthru(:), fswthru_vdr(:), fswthru_vdf(:)
  real(dbl), allocatable, target :: fswthru_idr(:), fswthru_idf(:), Tref(:), Qref(:), Uref(:)
  real(dbl), allocatable, target :: meltt(:), melts(:), meltb(:), meltl(:), congel(:)
  real(dbl), allocatable, target :: snoice(:), dsnow(:), mlt_onset(:), frz_onset(:)
  real(dbl), allocatable, target :: fpond(:), fsloss(:), wlat(:), Tbot(:), Tsnice(:)
  real(dbl), allocatable, target :: fbot(:), frazil(:), frazil_diag(:), meltsliq(:)
  real(dbl), allocatable, target :: rsiden(:,:)
  real(dbl), allocatable, target :: fsurfn(:,:), fcondtopn(:,:), fcondbotn(:,:), fsensn(:,:)
  real(dbl), allocatable, target :: flatn(:,:), meltsn(:,:), melttn(:,:), meltbn(:,:)
  real(dbl), allocatable, target :: congeln(:,:), snoicen(:,:), dsnown(:,:), meltsliqn(:,:)
  real(dbl), allocatable, target :: flatn_f(:,:), fsensn_f(:,:), fsurfn_f(:,:)
  real(dbl), allocatable, target :: fcondtopn_f(:,:)
  ! drag
  real(dbl), allocatable, target :: Cdn_atm_ratio(:), Cdn_ocn(:), Cdn_ocn_skin(:)
  real(dbl), allocatable, target :: Cdn_ocn_floe(:), Cdn_ocn_keel(:), Cdn_atm(:)
  real(dbl), allocatable, target :: Cdn_atm_skin(:), Cdn_atm_floe(:), Cdn_atm_pond(:)
  real(dbl), allocatable, target :: Cdn_atm_rdg(:), hfreebd(:), hdraft(:), hridge(:)
  real(dbl), allocatable, target :: distrdg(:), hkeel(:), dkeel(:), lfloe(:), dfloe(:)
  ! radiation
  real(dbl), allocatable, target :: fswsfcn(:,:), fswintn(:,:), fswthrun(:,:)
  real(dbl), allocatable, target :: fswthrun_vdr(:,:), fswthrun_vdf(:,:)
  real(dbl), allocatable, target :: fswthrun_idr(:,:), fswthrun_idf(:,:)
  real(dbl), allocatable, target :: fswpenln(:,:,:), Sswabsn(:,:,:), Iswabsn(:,:,:)
  real(dbl), allocatable, target :: albicen(:,:), albsnon(:,:), albpndn(:,:), apeffn(:,:)
  real(dbl), allocatable, target :: alvdrn(:,:), alidrn(:,:), alvdfn(:,:), alidfn(:,:)
  real(dbl), allocatable, target :: snowfracn(:,:), dhsn(:,:), ffracn(:,:)
  real(dbl), allocatable, target :: scale_factor(:), alvdr_ai(:), alvdf_ai(:), alidr_ai(:)
  real(dbl), allocatable, target :: alidf_ai(:), alvdr(:), alvdf(:), alidr(:), alidf(:)
  real(dbl), allocatable, target :: albice(:), albsno(:), albpnd(:), apeff_ai(:), snowfrac(:)
  real(dbl), allocatable, target :: fresh_ai(:), fsalt_ai(:), fhocn_ai(:), fswthru_ai(:)
  ! ridging
  real(dbl), allocatable, target :: rdg_conv(:), rdg_shear(:), dardg1dt(:), dardg2dt(:)
  real(dbl), allocatable, target :: dvirdgdt(:), opening(:), strength(:)
  real(dbl), allocatable, target :: aparticn(:,:), krdgn(:,:), aredistn(:,:), vredistn(:,:)
  real(dbl), allocatable, target :: dardg1ndt(:,:), dardg2ndt(:,:), dvirdgndt(:,:)
  real(dbl), allocatable, target :: araftn(:,:), vraftn(:,:)
  logical, allocatable :: first_ice(:,:)

  ! column that made Icepack abort (0: none)
  integer :: failed_column = 0
  ! Columns without any ice skip the Icepack calls whose result is known without them (see
  ! column_empty, radiation_empty); off for reference runs
  logical :: skip_empty = .true.

  public :: icb_set_param, icb_init, icb_allocate, icb_array, icb_query_int
  public :: icb_tracer_meta, icb_query_real, icb_init_columns, icb_step_thermo
  public :: icb_step_ridge, icb_step_radiation, icb_strength, icb_failed_column
  public :: icb_init_shortwave, icb_freezing_temperature, icb_reset_fluxes, icb_aggregate
  public :: icb_write_parameters, icb_set_skip_empty

contains

  ! ---------------------------------------------------------------------------------------------
  ! Defaults: those of CICE (cicecore/cicedyn/general/ice_init.F90), used when ice_in is silent
  subroutine icb_defaults()
    tr_iage = .false.; tr_FY = .false.; tr_lvl = .false.; tr_pond_lvl = .false.
    tr_pond_topo = .false.; tr_pond_sealvl = .false.; tr_aero = .false.; tr_fsd = .false.
    tr_iso = .false.; tr_snow = .false.
    kitd = 1; ktherm = 2; kcatbound = 1; kstrength = 1; krdg_partic = 1; krdg_redist = 1
    natmiter = 5
    mu_rdg = 3.0_dbl; Cf = 17.0_dbl; hi_min = 0.01_dbl; ksno = 0.3_dbl; ahmax = 0.3_dbl
    albicev = 0.78_dbl; albicei = 0.36_dbl; albsnowv = 0.98_dbl; albsnowi = 0.70_dbl
    R_ice = 0.0_dbl; R_pnd = 0.0_dbl; R_snw = 1.5_dbl; dT_mlt = 1.5_dbl; rsnw_mlt = 1500.0_dbl
    kalg = 0.6_dbl; ustar_min = 0.005_dbl; emissivity = 0.985_dbl
    hs0 = 0.03_dbl; hs1 = 0.03_dbl; hp1 = 0.01_dbl; dpscale = 1.0_dbl
    rfracmin = 0.15_dbl; rfracmax = 0.85_dbl; pndaspect = 0.8_dbl; apnd_sl = 0.27_dbl
    a_rapid_mode = 0.5e-3_dbl; Rac_rapid_mode = 10.0_dbl; aspect_rapid_mode = 1.0_dbl
    dSdt_slow_mode = -5.0e-8_dbl; phi_c_slow_mode = 0.05_dbl; phi_i_mushy = 0.85_dbl
    Tliquidus_max = 0.0_dbl; floediam = 300.0_dbl; hfrazilmin = 0.05_dbl
    atmiter_conv = 0.0_dbl; ice_ref_salinity = 4.0_dbl; sw_frac = 0.9_dbl; sw_dtemp = 0.02_dbl
    rsnw_fall = 100.0_dbl; rsnw_tmax = 1500.0_dbl; rhosnew = 100.0_dbl; rhosmin = 100.0_dbl
    rhosmax = 450.0_dbl; windmin = 10.0_dbl; drhosdwind = 27.3_dbl; snwlvlfac = 0.3_dbl
    calc_Tsfc = .true.; calc_strair = .true.; formdrag = .false.; highfreq = .false.
    update_ocn_f = .false.; conserv_check = .false.; sw_redist = .false.
    calc_dragio = .false.; use_smliq_pnd = .false.; snwgrain = .false.
    shortwave = 'dEdd'; albedo_type = 'ccsm3'; conduct = 'bubbly'; atmbndy = 'similarity'
    frzpnd = 'cesm'; tfrz_option = 'mushy'; fbot_xfer_type = 'constant'
    cpl_frazil = 'fresh_ice_correction'; congel_freeze = 'two-step'
    saltflux_option = 'constant'; snwredist = 'none'; snw_aging_table = 'test'
    wave_spec_type = 'none'
  end subroutine icb_defaults

  ! ---------------------------------------------------------------------------------------------
  !> Set one ice_in parameter (key lower case, value as written in the namelist). Returns 1 if
  !> the key is a column-physics parameter, 0 otherwise (the caller decides what to do with it).
  function icb_set_param(ckey, cval) result(used) bind(C, name='icb_set_param')
    character(kind=c_char), intent(in) :: ckey(*), cval(*)
    integer(c_int) :: used
    character(len=cll) :: key, val
    logical, save :: first = .true.
    if (first) then
      call icb_defaults()
      first = .false.
    endif
    call c2f(ckey, key)
    call c2f(cval, val)
    used = 1
    select case (trim(key))
    case ('ncat');            ncat = ival(val)
    case ('nilyr');           nilyr = ival(val)
    case ('nslyr');           nslyr = ival(val)
    case ('nblyr');           nblyr = ival(val)
    case ('nfsd');            nfsd = ival(val)
    case ('kcatbound');       kcatbound = ival(val)
    case ('tr_iage');         tr_iage = lval(val)
    case ('tr_fy');           tr_FY = lval(val)
    case ('tr_lvl');          tr_lvl = lval(val)
    case ('tr_pond_lvl');     tr_pond_lvl = lval(val)
    case ('tr_pond_topo');    tr_pond_topo = lval(val)
    case ('tr_pond_sealvl');  tr_pond_sealvl = lval(val)
    case ('tr_aero');         tr_aero = lval(val)
    case ('tr_fsd');          tr_fsd = lval(val)
    case ('tr_iso');          tr_iso = lval(val)
    case ('tr_snow');         tr_snow = lval(val)
    case ('kitd');            kitd = ival(val)
    case ('ktherm');          ktherm = ival(val)
    case ('conduct');         conduct = sval(val)
    case ('a_rapid_mode');    a_rapid_mode = rval(val)
    case ('rac_rapid_mode');  Rac_rapid_mode = rval(val)
    case ('aspect_rapid_mode'); aspect_rapid_mode = rval(val)
    case ('dsdt_slow_mode');  dSdt_slow_mode = rval(val)
    case ('phi_c_slow_mode'); phi_c_slow_mode = rval(val)
    case ('phi_i_mushy');     phi_i_mushy = rval(val)
    case ('tliquidus_max');   Tliquidus_max = rval(val)
    case ('floediam');        floediam = rval(val)
    case ('hfrazilmin');      hfrazilmin = rval(val)
    case ('kstrength');       kstrength = ival(val)
    case ('krdg_partic');     krdg_partic = ival(val)
    case ('krdg_redist');     krdg_redist = ival(val)
    case ('mu_rdg');          mu_rdg = rval(val)
    case ('cf');              Cf = rval(val)
    case ('shortwave');       shortwave = sval(val)
    case ('albedo_type');     albedo_type = sval(val)
    case ('albicev');         albicev = rval(val)
    case ('albicei');         albicei = rval(val)
    case ('albsnowv');        albsnowv = rval(val)
    case ('albsnowi');        albsnowi = rval(val)
    case ('ahmax');           ahmax = rval(val)
    case ('r_ice');           R_ice = rval(val)
    case ('r_pnd');           R_pnd = rval(val)
    case ('r_snw');           R_snw = rval(val)
    case ('dt_mlt');          dT_mlt = rval(val)
    case ('rsnw_mlt');        rsnw_mlt = rval(val)
    case ('kalg');            kalg = rval(val)
    case ('sw_redist');       sw_redist = lval(val)
    case ('sw_frac');         sw_frac = rval(val)
    case ('sw_dtemp');        sw_dtemp = rval(val)
    case ('hp1');             hp1 = rval(val)
    case ('hs0');             hs0 = rval(val)
    case ('hs1');             hs1 = rval(val)
    case ('dpscale');         dpscale = rval(val)
    case ('frzpnd');          frzpnd = sval(val)
    case ('rfracmin');        rfracmin = rval(val)
    case ('rfracmax');        rfracmax = rval(val)
    case ('pndaspect');       pndaspect = rval(val)
    case ('apnd_sl');         apnd_sl = rval(val)
    case ('snwredist');       snwredist = sval(val)
    case ('snwgrain');        snwgrain = lval(val)
    case ('use_smliq_pnd');   use_smliq_pnd = lval(val)
    case ('snw_aging_table'); snw_aging_table = sval(val)
    case ('rsnw_fall');       rsnw_fall = rval(val)
    case ('rsnw_tmax');       rsnw_tmax = rval(val)
    case ('rhosnew');         rhosnew = rval(val)
    case ('rhosmin');         rhosmin = rval(val)
    case ('rhosmax');         rhosmax = rval(val)
    case ('windmin');         windmin = rval(val)
    case ('drhosdwind');      drhosdwind = rval(val)
    case ('snwlvlfac');       snwlvlfac = rval(val)
    case ('formdrag');        formdrag = lval(val)
    case ('atmbndy');         atmbndy = sval(val)
    case ('calc_strair');     calc_strair = lval(val)
    case ('calc_tsfc');       calc_Tsfc = lval(val)
    case ('highfreq');        highfreq = lval(val)
    case ('natmiter');        natmiter = ival(val)
    case ('atmiter_conv');    atmiter_conv = rval(val)
    case ('ustar_min');       ustar_min = rval(val)
    case ('emissivity');      emissivity = rval(val)
    case ('fbot_xfer_type');  fbot_xfer_type = sval(val)
    case ('update_ocn_f');    update_ocn_f = lval(val)
    case ('tfrz_option');     tfrz_option = sval(val)
    case ('saltflux_option'); saltflux_option = sval(val)
    case ('ice_ref_salinity'); ice_ref_salinity = rval(val)
    case ('cpl_frazil');      cpl_frazil = sval(val)
    case ('congel_freeze');   congel_freeze = sval(val)
    case ('calc_dragio');     calc_dragio = lval(val)
    case ('conserv_check');   conserv_check = lval(val)
    case ('hi_min');          hi_min = rval(val)
    case ('ksno');            ksno = rval(val)
    case ('wave_spec_type');  wave_spec_type = sval(val)
    case default
      used = 0
    end select
  end function icb_set_param

  ! ---------------------------------------------------------------------------------------------
  !> One-time initialisation of Icepack (parameters, tracers, ITD, thermodynamics, radiation,
  !> orbit), in the order of the reference driver. Returns 0 on success.
  function icb_init() result(ierr) bind(C, name='icb_init')
    integer(c_int) :: ierr
    integer :: it
    logical :: wave_spec
    character(len=*), parameter :: subname = 'icb_init'

    ierr = 0
    call icepack_configure()
    if (check(subname)) then
      ierr = 1; return
    endif

    ! derived switches, as in icedrv_init input_data
    tr_pond = tr_pond_lvl .or. tr_pond_topo .or. tr_pond_sealvl
    if (trim(fbot_xfer_type) == 'Cdn_ocn' .and. .not. formdrag) fbot_xfer_type = 'constant'
    wave_spec = .false.
    if (tr_fsd .and. trim(wave_spec_type) /= 'none') wave_spec = .true.

    ! tracer indices (icedrv_init input_data)
    max_ntrcr = 1 + nilyr + nslyr + nilyr + 1 + 1 + 2 + 3 + 4 * nslyr + nfsd + 2 * max(n_iso, 0) &
              + 4 * max(n_aero, 0) + 1
    nt_Tsfc = 1; ntrcr = 1
    nt_qice = ntrcr + 1; ntrcr = ntrcr + nilyr
    nt_qsno = ntrcr + 1; ntrcr = ntrcr + nslyr
    nt_sice = ntrcr + 1; ntrcr = ntrcr + nilyr
    nt_iage = max_ntrcr
    if (tr_iage) then
      ntrcr = ntrcr + 1; nt_iage = ntrcr
    endif
    nt_FY = max_ntrcr
    if (tr_FY) then
      ntrcr = ntrcr + 1; nt_FY = ntrcr
    endif
    nt_alvl = max_ntrcr; nt_vlvl = max_ntrcr
    if (tr_lvl) then
      ntrcr = ntrcr + 1; nt_alvl = ntrcr
      ntrcr = ntrcr + 1; nt_vlvl = ntrcr
    endif
    nt_apnd = max_ntrcr; nt_hpnd = max_ntrcr; nt_ipnd = max_ntrcr
    if (tr_pond) then
      ntrcr = ntrcr + 1; nt_apnd = ntrcr
      ntrcr = ntrcr + 1; nt_hpnd = ntrcr
      if (tr_pond_lvl .or. tr_pond_topo) then
        ntrcr = ntrcr + 1; nt_ipnd = ntrcr
      endif
    endif
    nt_smice = max_ntrcr; nt_smliq = max_ntrcr; nt_rhos = max_ntrcr; nt_rsnw = max_ntrcr
    if (tr_snow) then
      nt_smice = ntrcr + 1; ntrcr = ntrcr + nslyr
      nt_smliq = ntrcr + 1; ntrcr = ntrcr + nslyr
      nt_rhos = ntrcr + 1; ntrcr = ntrcr + nslyr
      nt_rsnw = ntrcr + 1; ntrcr = ntrcr + nslyr
    endif
    nt_fsd = max_ntrcr
    if (tr_fsd) then
      nt_fsd = ntrcr + 1; ntrcr = ntrcr + nfsd
    endif
    nt_isosno = max_ntrcr; nt_isoice = max_ntrcr
    nt_aero = max_ntrcr - 4 * n_aero
    if (ntrcr > max_ntrcr - 1) then
      write(*, *) subname, ': too many tracers ', ntrcr, max_ntrcr
      ierr = 2; return
    endif

    call icepack_init_parameters(ustar_min_in=ustar_min, Cf_in=Cf, &
         albicev_in=albicev, albicei_in=albicei, ksno_in=ksno, &
         albsnowv_in=albsnowv, albsnowi_in=albsnowi, hi_min_in=hi_min, &
         natmiter_in=natmiter, ahmax_in=ahmax, shortwave_in=shortwave, &
         atmiter_conv_in=atmiter_conv, calc_dragio_in=calc_dragio, &
         albedo_type_in=albedo_type, R_ice_in=R_ice, R_pnd_in=R_pnd, &
         R_snw_in=R_snw, dT_mlt_in=dT_mlt, rsnw_mlt_in=rsnw_mlt, &
         kstrength_in=kstrength, krdg_partic_in=krdg_partic, &
         krdg_redist_in=krdg_redist, mu_rdg_in=mu_rdg, &
         atmbndy_in=atmbndy, calc_strair_in=calc_strair, &
         formdrag_in=formdrag, highfreq_in=highfreq, emissivity_in=emissivity, &
         kitd_in=kitd, kcatbound_in=kcatbound, hs0_in=hs0, &
         dpscale_in=dpscale, frzpnd_in=frzpnd, &
         rfracmin_in=rfracmin, rfracmax_in=rfracmax, &
         pndaspect_in=pndaspect, hs1_in=hs1, hp1_in=hp1, &
         floediam_in=floediam, hfrazilmin_in=hfrazilmin, &
         ktherm_in=ktherm, calc_Tsfc_in=calc_Tsfc, &
         conduct_in=conduct, a_rapid_mode_in=a_rapid_mode, &
         update_ocn_f_in=update_ocn_f, cpl_frazil_in=cpl_frazil, &
         Rac_rapid_mode_in=Rac_rapid_mode, aspect_rapid_mode_in=aspect_rapid_mode, &
         dSdt_slow_mode_in=dSdt_slow_mode, phi_c_slow_mode_in=phi_c_slow_mode, &
         Tliquidus_max_in=Tliquidus_max, phi_i_mushy_in=phi_i_mushy, &
         conserv_check_in=conserv_check, congel_freeze_in=congel_freeze, &
         tfrz_option_in=tfrz_option, saltflux_option_in=saltflux_option, &
         ice_ref_salinity_in=ice_ref_salinity, kalg_in=kalg, &
         fbot_xfer_type_in=fbot_xfer_type, &
         wave_spec_type_in=wave_spec_type, wave_spec_in=wave_spec, &
         sw_redist_in=sw_redist, sw_frac_in=sw_frac, sw_dtemp_in=sw_dtemp, &
         snwredist_in=snwredist, use_smliq_pnd_in=use_smliq_pnd, &
         snw_aging_table_in=snw_aging_table, &
         snwgrain_in=snwgrain, rsnw_fall_in=rsnw_fall, rsnw_tmax_in=rsnw_tmax, &
         rhosnew_in=rhosnew, rhosmin_in=rhosmin, rhosmax_in=rhosmax, &
         windmin_in=windmin, drhosdwind_in=drhosdwind, snwlvlfac_in=snwlvlfac)
    call icepack_init_tracer_sizes(ntrcr_in=ntrcr, ntrcr_o_in=ntrcr, ncat_in=ncat, nilyr_in=nilyr, &
         nslyr_in=nslyr, nblyr_in=nblyr, nfsd_in=nfsd, n_iso_in=n_iso, n_aero_in=n_aero)
    call icepack_init_tracer_flags(tr_iage_in=tr_iage, tr_FY_in=tr_FY, tr_lvl_in=tr_lvl, &
         tr_aero_in=tr_aero, tr_iso_in=tr_iso, tr_snow_in=tr_snow, tr_pond_in=tr_pond, &
         tr_pond_lvl_in=tr_pond_lvl, tr_pond_topo_in=tr_pond_topo, tr_fsd_in=tr_fsd)
    call icepack_init_tracer_indices(nt_Tsfc_in=nt_Tsfc, nt_sice_in=nt_sice, &
         nt_qice_in=nt_qice, nt_qsno_in=nt_qsno, nt_iage_in=nt_iage, nt_fy_in=nt_FY, &
         nt_alvl_in=nt_alvl, nt_vlvl_in=nt_vlvl, nt_apnd_in=nt_apnd, nt_hpnd_in=nt_hpnd, &
         nt_ipnd_in=nt_ipnd, nt_smice_in=nt_smice, nt_smliq_in=nt_smliq, &
         nt_rhos_in=nt_rhos, nt_rsnw_in=nt_rsnw, nt_aero_in=nt_aero, nt_fsd_in=nt_fsd, &
         nt_isosno_in=nt_isosno, nt_isoice_in=nt_isoice)
    if (check(subname)) then
      ierr = 3; return
    endif
    call icepack_query_tracer_sizes(nbtrcr_out=nbtrcr, nbtrcr_sw_out=nbtrcr_sw)

    ! tracer dependencies (icedrv_init init_state)
    allocate(trcr_depend(ntrcr), n_trcr_strata(ntrcr), nt_strata(ntrcr, 2), trcr_base(ntrcr, 3))
    trcr_depend(:) = 0
    trcr_depend(nt_Tsfc) = 0
    trcr_depend(nt_sice:nt_sice + nilyr - 1) = 1
    trcr_depend(nt_qice:nt_qice + nilyr - 1) = 1
    trcr_depend(nt_qsno:nt_qsno + nslyr - 1) = 2
    if (tr_iage) trcr_depend(nt_iage) = 1
    if (tr_FY)   trcr_depend(nt_FY) = 0
    if (tr_lvl) then
      trcr_depend(nt_alvl) = 0
      trcr_depend(nt_vlvl) = 1
    endif
    if (tr_pond_lvl) then
      trcr_depend(nt_apnd) = 2 + nt_alvl
      trcr_depend(nt_hpnd) = 2 + nt_apnd
      trcr_depend(nt_ipnd) = 2 + nt_apnd
    endif
    if (tr_pond_topo) then
      trcr_depend(nt_apnd) = 0
      trcr_depend(nt_hpnd) = 2 + nt_apnd
      trcr_depend(nt_ipnd) = 2 + nt_apnd
    endif
    trcr_base(:, :) = 0.0_dbl
    do it = 1, ntrcr
      if (trcr_depend(it) == 0) then
        trcr_base(it, 1) = 1.0_dbl
      elseif (trcr_depend(it) == 1) then
        trcr_base(it, 2) = 1.0_dbl
      elseif (trcr_depend(it) == 2) then
        trcr_base(it, 3) = 1.0_dbl
      else
        trcr_base(it, 1) = 1.0_dbl
      endif
      n_trcr_strata(it) = 0
      nt_strata(it, :) = 0
    enddo
    if (tr_pond_lvl) then
      n_trcr_strata(nt_apnd) = 1
      nt_strata(nt_apnd, 1) = nt_alvl
      n_trcr_strata(nt_hpnd) = 2
      nt_strata(nt_hpnd, 2) = nt_apnd
      nt_strata(nt_hpnd, 1) = nt_alvl
      n_trcr_strata(nt_ipnd) = 2
      nt_strata(nt_ipnd, 2) = nt_apnd
      nt_strata(nt_ipnd, 1) = nt_alvl
    endif
    if (tr_pond_topo) then
      n_trcr_strata(nt_hpnd) = 1
      nt_strata(nt_hpnd, 1) = nt_apnd
      n_trcr_strata(nt_ipnd) = 1
      nt_strata(nt_ipnd, 1) = nt_apnd
    endif

    ! ITD bounds
    allocate(hin_max(0:ncat), c_hi_range(ncat))
    call icepack_init_itd(hin_max=hin_max)
    call tl_init(ncat, nilyr, nslyr, ntrcr, nt_Tsfc, nt_qice, nt_sice, nt_qsno, hin_max)
    call icepack_init_itd_hist(c_hi_range=c_hi_range, hin_max=hin_max)
    if (check(subname)) then
      ierr = 4; return
    endif

    ! radiation tables and orbit
    if (shortwave(1:4) == 'dEdd') call icepack_init_orbit()
    call icepack_init_radiation()
    if (check(subname)) then
      ierr = 5; return
    endif
  end function icb_init

  ! ---------------------------------------------------------------------------------------------
  !> Allocate n columns at latitudes/longitudes (degrees), with their wet mask.
  subroutine icb_allocate(n, lat_deg, lon_deg, wet) bind(C, name='icb_allocate')
    integer(c_int), value, intent(in) :: n
    real(c_double), intent(in) :: lat_deg(n), lon_deg(n), wet(n)
    real(dbl) :: pi, depressT, vonkar, zref, iceruf, dragio, stefan_boltzmann, Tffresh
    real(dbl) :: sprofile(nilyr + 1)
    integer :: i, k

    call icb_deallocate()
    ncol = n
    call icepack_query_parameters(pi_out=pi, depressT_out=depressT, vonkar_out=vonkar, &
         zref_out=zref, iceruf_out=iceruf, dragio_out=dragio, &
         stefan_boltzmann_out=stefan_boltzmann, Tffresh_out=Tffresh)

    allocate(tlat(n), tlon(n), tmaskr(n), tmask(n), lmask_n(n), lmask_s(n))
    tlat = lat_deg * pi / 180.0_dbl
    tlon = lon_deg * pi / 180.0_dbl
    tmaskr = wet
    tmask = wet > 0.5_dbl
    lmask_n = lat_deg >= 0.0_dbl
    lmask_s = lat_deg < 0.0_dbl

    allocate(aicen(ncat, n), vicen(ncat, n), vsnon(ncat, n), trcrn(ntrcr, ncat, n))
    allocate(aice(n), vice(n), vsno(n), aice0(n), trcr(ntrcr, n))
    allocate(aicen_init(ncat, n), vicen_init(ncat, n), vsnon_init(ncat, n), aice_init(n))
    aicen = 0; vicen = 0; vsnon = 0; trcrn = 0; aice = 0; vice = 0; vsno = 0; aice0 = 1
    trcr = 0; aicen_init = 0; vicen_init = 0; vsnon_init = 0; aice_init = 0

    allocate(zlvl(n), uatm(n), vatm(n), wind(n), potT(n), Tair(n), Qa(n), rhoa(n))
    allocate(frain(n), fsnow(n), flw(n), swvdr(n), swvdf(n), swidr(n), swidf(n))
    allocate(coszen(n), strax(n), stray(n))
    zlvl = 10.0_dbl; uatm = 0; vatm = 0; wind = 0; potT = 263.15_dbl; Tair = 263.15_dbl
    Qa = 0.001_dbl; rhoa = 1.3_dbl; frain = 0; fsnow = 0; flw = 230.0_dbl
    swvdr = 0; swvdf = 0; swidr = 0; swidf = 0; coszen = 0; strax = 0; stray = 0

    allocate(sst(n), sss(n), Tf(n), frzmlt(n), frzmlt_init(n), strocnxT(n), strocnyT(n))
    allocate(uvelT(n), vvelT(n), salinz(nilyr + 1, n), Tmltz(nilyr + 1, n))
    sss = 34.0_dbl; sst = -1.8_dbl; frzmlt = 0; frzmlt_init = 0; strocnxT = 0; strocnyT = 0
    uvelT = 0; vvelT = 0
    do i = 1, n
      Tf(i) = icepack_sea_freezing_temperature(sss(i))
    enddo
    call icepack_init_salinity(sprofile=sprofile)
    do i = 1, n
      do k = 1, nilyr + 1
        salinz(k, i) = sprofile(k)
        Tmltz(k, i) = -salinz(k, i) * depressT
      enddo
    enddo

    allocate(strairxT(n), strairyT(n), fsurf(n), fcondtop(n), fcondbot(n), fsens(n))
    allocate(flat(n), fswabs(n), flwout(n), evap(n), evaps(n), evapi(n), fresh(n))
    allocate(fsalt(n), fhocn(n), fswthru(n), fswthru_vdr(n), fswthru_vdf(n))
    allocate(fswthru_idr(n), fswthru_idf(n), Tref(n), Qref(n), Uref(n), meltt(n))
    allocate(melts(n), meltb(n), meltl(n), congel(n), snoice(n), dsnow(n), mlt_onset(n))
    allocate(frz_onset(n), fpond(n), fsloss(n), wlat(n), Tbot(n), Tsnice(n), fbot(n))
    allocate(frazil(n), frazil_diag(n), meltsliq(n), rsiden(ncat, n))
    allocate(fsurfn(ncat, n), fcondtopn(ncat, n), fcondbotn(ncat, n), fsensn(ncat, n))
    allocate(flatn(ncat, n), meltsn(ncat, n), melttn(ncat, n), meltbn(ncat, n))
    allocate(congeln(ncat, n), snoicen(ncat, n), dsnown(ncat, n), meltsliqn(ncat, n))
    allocate(flatn_f(ncat, n), fsensn_f(ncat, n), fsurfn_f(ncat, n), fcondtopn_f(ncat, n))
    strairxT = 0; strairyT = 0; fsurf = 0; fcondtop = 0; fcondbot = 0; fsens = 0; flat = 0
    fswabs = 0; flwout = -stefan_boltzmann * Tffresh**4; evap = 0; evaps = 0; evapi = 0
    fresh = 0; fsalt = 0; fhocn = 0; fswthru = 0; fswthru_vdr = 0; fswthru_vdf = 0
    fswthru_idr = 0; fswthru_idf = 0; Tref = 0; Qref = 0; Uref = 0; meltt = 0; melts = 0
    meltb = 0; meltl = 0; congel = 0; snoice = 0; dsnow = 0; mlt_onset = 0; frz_onset = 0
    fpond = 0; fsloss = 0; wlat = 0; Tbot = 0; Tsnice = 0; fbot = 0; frazil = 0
    frazil_diag = 0; meltsliq = 0; rsiden = 0; fsurfn = 0; fcondtopn = 0; fcondbotn = 0
    fsensn = 0; flatn = 0; meltsn = 0; melttn = 0; meltbn = 0; congeln = 0; snoicen = 0
    dsnown = 0; meltsliqn = 0; flatn_f = 0; fsensn_f = 0; fsurfn_f = 0; fcondtopn_f = 0

    allocate(Cdn_atm_ratio(n), Cdn_ocn(n), Cdn_ocn_skin(n), Cdn_ocn_floe(n))
    allocate(Cdn_ocn_keel(n), Cdn_atm(n), Cdn_atm_skin(n), Cdn_atm_floe(n), Cdn_atm_pond(n))
    allocate(Cdn_atm_rdg(n), hfreebd(n), hdraft(n), hridge(n), distrdg(n), hkeel(n))
    allocate(dkeel(n), lfloe(n), dfloe(n))
    Cdn_atm_ratio = 0; Cdn_ocn = dragio; Cdn_ocn_skin = 0; Cdn_ocn_floe = 0; Cdn_ocn_keel = 0
    Cdn_atm = (vonkar / log(zref / iceruf)) * (vonkar / log(zref / iceruf))
    Cdn_atm_skin = 0; Cdn_atm_floe = 0; Cdn_atm_pond = 0; Cdn_atm_rdg = 0; hfreebd = 0
    hdraft = 0; hridge = 0; distrdg = 0; hkeel = 0; dkeel = 0; lfloe = 0; dfloe = 0

    allocate(fswsfcn(ncat, n), fswintn(ncat, n), fswthrun(ncat, n), fswthrun_vdr(ncat, n))
    allocate(fswthrun_vdf(ncat, n), fswthrun_idr(ncat, n), fswthrun_idf(ncat, n))
    allocate(fswpenln(nilyr + 1, ncat, n), Sswabsn(nslyr, ncat, n), Iswabsn(nilyr, ncat, n))
    allocate(albicen(ncat, n), albsnon(ncat, n), albpndn(ncat, n), apeffn(ncat, n))
    allocate(alvdrn(ncat, n), alidrn(ncat, n), alvdfn(ncat, n), alidfn(ncat, n))
    allocate(snowfracn(ncat, n), dhsn(ncat, n), ffracn(ncat, n))
    allocate(scale_factor(n), alvdr_ai(n), alvdf_ai(n), alidr_ai(n), alidf_ai(n))
    allocate(alvdr(n), alvdf(n), alidr(n), alidf(n), albice(n), albsno(n), albpnd(n))
    allocate(apeff_ai(n), snowfrac(n), fresh_ai(n), fsalt_ai(n), fhocn_ai(n), fswthru_ai(n))
    fswsfcn = 0; fswintn = 0; fswthrun = 0; fswthrun_vdr = 0; fswthrun_vdf = 0
    fswthrun_idr = 0; fswthrun_idf = 0; fswpenln = 0; Sswabsn = 0; Iswabsn = 0
    albicen = 0; albsnon = 0; albpndn = 0; apeffn = 0; alvdrn = 0; alidrn = 0; alvdfn = 0
    alidfn = 0; snowfracn = 0; dhsn = 0; ffracn = 0; scale_factor = 1; alvdr_ai = 0
    alvdf_ai = 0; alidr_ai = 0; alidf_ai = 0; alvdr = 0; alvdf = 0; alidr = 0; alidf = 0
    albice = 0; albsno = 0; albpnd = 0; apeff_ai = 0; snowfrac = 0; fresh_ai = 0
    fsalt_ai = 0; fhocn_ai = 0; fswthru_ai = 0

    allocate(rdg_conv(n), rdg_shear(n), dardg1dt(n), dardg2dt(n), dvirdgdt(n), opening(n))
    allocate(strength(n), aparticn(ncat, n), krdgn(ncat, n), aredistn(ncat, n))
    allocate(vredistn(ncat, n), dardg1ndt(ncat, n), dardg2ndt(ncat, n), dvirdgndt(ncat, n))
    allocate(araftn(ncat, n), vraftn(ncat, n), first_ice(ncat, n))
    rdg_conv = 0; rdg_shear = 0; dardg1dt = 0; dardg2dt = 0; dvirdgdt = 0; opening = 0
    strength = 0; aparticn = 0; krdgn = 1; aredistn = 0; vredistn = 0; dardg1ndt = 0
    dardg2ndt = 0; dvirdgndt = 0; araftn = 0; vraftn = 0; first_ice = .false.
  end subroutine icb_allocate

  subroutine icb_deallocate()
    if (.not. allocated(tlat)) return
    deallocate(tlat, tlon, tmaskr, tmask, lmask_n, lmask_s)
    deallocate(aicen, vicen, vsnon, trcrn, aice, vice, vsno, aice0, trcr)
    deallocate(aicen_init, vicen_init, vsnon_init, aice_init)
    deallocate(zlvl, uatm, vatm, wind, potT, Tair, Qa, rhoa, frain, fsnow, flw)
    deallocate(swvdr, swvdf, swidr, swidf, coszen, strax, stray)
    deallocate(sst, sss, Tf, frzmlt, frzmlt_init, strocnxT, strocnyT, uvelT, vvelT)
    deallocate(salinz, Tmltz)
    deallocate(strairxT, strairyT, fsurf, fcondtop, fcondbot, fsens, flat, fswabs, flwout)
    deallocate(evap, evaps, evapi, fresh, fsalt, fhocn, fswthru, fswthru_vdr, fswthru_vdf)
    deallocate(fswthru_idr, fswthru_idf, Tref, Qref, Uref, meltt, melts, meltb, meltl)
    deallocate(congel, snoice, dsnow, mlt_onset, frz_onset, fpond, fsloss, wlat, Tbot)
    deallocate(Tsnice, fbot, frazil, frazil_diag, meltsliq, rsiden)
    deallocate(fsurfn, fcondtopn, fcondbotn, fsensn, flatn, meltsn, melttn, meltbn)
    deallocate(congeln, snoicen, dsnown, meltsliqn, flatn_f, fsensn_f, fsurfn_f, fcondtopn_f)
    deallocate(Cdn_atm_ratio, Cdn_ocn, Cdn_ocn_skin, Cdn_ocn_floe, Cdn_ocn_keel, Cdn_atm)
    deallocate(Cdn_atm_skin, Cdn_atm_floe, Cdn_atm_pond, Cdn_atm_rdg, hfreebd, hdraft)
    deallocate(hridge, distrdg, hkeel, dkeel, lfloe, dfloe)
    deallocate(fswsfcn, fswintn, fswthrun, fswthrun_vdr, fswthrun_vdf, fswthrun_idr)
    deallocate(fswthrun_idf, fswpenln, Sswabsn, Iswabsn, albicen, albsnon, albpndn, apeffn)
    deallocate(alvdrn, alidrn, alvdfn, alidfn, snowfracn, dhsn, ffracn, scale_factor)
    deallocate(alvdr_ai, alvdf_ai, alidr_ai, alidf_ai, alvdr, alvdf, alidr, alidf)
    deallocate(albice, albsno, albpnd, apeff_ai, snowfrac, fresh_ai, fsalt_ai, fhocn_ai)
    deallocate(fswthru_ai)
    deallocate(rdg_conv, rdg_shear, dardg1dt, dardg2dt, dvirdgdt, opening, strength)
    deallocate(aparticn, krdgn, aredistn, vredistn, dardg1ndt, dardg2ndt, dvirdgndt)
    deallocate(araftn, vraftn, first_ice)
    ncol = 0
  end subroutine icb_deallocate

  ! ---------------------------------------------------------------------------------------------
  !> Pointer to a column array by name, with its rank and shape (Fortran order). Returns a null
  !> pointer for an unknown name.
  function icb_array(cname, rank, shape) result(ptr) bind(C, name='icb_array')
    character(kind=c_char), intent(in) :: cname(*)
    integer(c_int), intent(out) :: rank
    integer(c_int), intent(out) :: shape(3)
    type(c_ptr) :: ptr
    character(len=cll) :: name
    call c2f(cname, name)
    ptr = c_null_ptr
    rank = 0
    shape = 0
    select case (trim(name))
    ! state
    case ('aicen');        call p2(aicen)
    case ('vicen');        call p2(vicen)
    case ('vsnon');        call p2(vsnon)
    case ('trcrn');        call p3(trcrn)
    case ('aice');         call p1(aice)
    case ('vice');         call p1(vice)
    case ('vsno');         call p1(vsno)
    case ('aice0');        call p1(aice0)
    case ('trcr');         call p2(trcr)
    ! forcing
    case ('zlvl');         call p1(zlvl)
    case ('uatm');         call p1(uatm)
    case ('vatm');         call p1(vatm)
    case ('wind');         call p1(wind)
    case ('potT');         call p1(potT)
    case ('Tair');         call p1(Tair)
    case ('Qa');           call p1(Qa)
    case ('rhoa');         call p1(rhoa)
    case ('frain');        call p1(frain)
    case ('fsnow');        call p1(fsnow)
    case ('flw');          call p1(flw)
    case ('swvdr');        call p1(swvdr)
    case ('swvdf');        call p1(swvdf)
    case ('swidr');        call p1(swidr)
    case ('swidf');        call p1(swidf)
    case ('coszen');       call p1(coszen)
    case ('sst');          call p1(sst)
    case ('sss');          call p1(sss)
    case ('Tf');           call p1(Tf)
    case ('frzmlt');       call p1(frzmlt)
    case ('strocnxT');     call p1(strocnxT)
    case ('strocnyT');     call p1(strocnyT)
    case ('uvelT');        call p1(uvelT)
    case ('vvelT');        call p1(vvelT)
    ! fluxes and diagnostics
    case ('strairxT');     call p1(strairxT)
    case ('strairyT');     call p1(strairyT)
    case ('fsurf');        call p1(fsurf)
    case ('fsens');        call p1(fsens)
    case ('flat');         call p1(flat)
    case ('fswabs');       call p1(fswabs)
    case ('flwout');       call p1(flwout)
    case ('evap');         call p1(evap)
    case ('fresh');        call p1(fresh)
    case ('fsalt');        call p1(fsalt)
    case ('fhocn');        call p1(fhocn)
    case ('fswthru');      call p1(fswthru)
    case ('fbot');         call p1(fbot)
    case ('Tref');         call p1(Tref)
    case ('Qref');         call p1(Qref)
    case ('meltt');        call p1(meltt)
    case ('melts');        call p1(melts)
    case ('meltb');        call p1(meltb)
    case ('meltl');        call p1(meltl)
    case ('congel');       call p1(congel)
    case ('snoice');       call p1(snoice)
    case ('frazil');       call p1(frazil)
    case ('fpond');        call p1(fpond)
    case ('scale_factor'); call p1(scale_factor)
    case ('alvdr_ai');     call p1(alvdr_ai)
    case ('alvdf_ai');     call p1(alvdf_ai)
    case ('alidr_ai');     call p1(alidr_ai)
    case ('alidf_ai');     call p1(alidf_ai)
    case ('dhsn');         call p2(dhsn)
    case ('ffracn');       call p2(ffracn)
    case ('rdg_conv');     call p1(rdg_conv)
    case ('rdg_shear');    call p1(rdg_shear)
    case ('strength');     call p1(strength)
    case ('opening');      call p1(opening)
    case ('dardg1dt');     call p1(dardg1dt)
    case ('dardg2dt');     call p1(dardg2dt)
    case ('dvirdgdt');     call p1(dvirdgdt)
    end select
  contains
    subroutine p1(a)
      real(dbl), target, intent(in) :: a(:)
      ptr = c_loc(a(1)); rank = 1; shape(1) = size(a, 1)
    end subroutine p1
    subroutine p2(a)
      real(dbl), target, intent(in) :: a(:,:)
      ptr = c_loc(a(1, 1)); rank = 2; shape(1:2) = [size(a, 1), size(a, 2)]
    end subroutine p2
    subroutine p3(a)
      real(dbl), target, intent(in) :: a(:,:,:)
      ptr = c_loc(a(1, 1, 1)); rank = 3; shape = [size(a, 1), size(a, 2), size(a, 3)]
    end subroutine p3
  end function icb_array

  ! ---------------------------------------------------------------------------------------------
  !> Integer settings by name (sizes, tracer indices, flags as 0/1); -1 for an unknown name.
  function icb_query_int(cname) result(v) bind(C, name='icb_query_int')
    character(kind=c_char), intent(in) :: cname(*)
    integer(c_int) :: v
    character(len=cll) :: name
    call c2f(cname, name)
    select case (trim(name))
    case ('ncat');         v = ncat
    case ('nilyr');        v = nilyr
    case ('nslyr');        v = nslyr
    case ('ntrcr');        v = ntrcr
    case ('nt_Tsfc');      v = nt_Tsfc
    case ('nt_qice');      v = nt_qice
    case ('nt_qsno');      v = nt_qsno
    case ('nt_sice');      v = nt_sice
    case ('nt_iage');      v = merge(nt_iage, 0, tr_iage)
    case ('nt_FY');        v = merge(nt_FY, 0, tr_FY)
    case ('nt_alvl');      v = merge(nt_alvl, 0, tr_lvl)
    case ('nt_vlvl');      v = merge(nt_vlvl, 0, tr_lvl)
    case ('nt_apnd');      v = merge(nt_apnd, 0, tr_pond)
    case ('nt_hpnd');      v = merge(nt_hpnd, 0, tr_pond)
    case ('nt_ipnd');      v = merge(nt_ipnd, 0, tr_pond_lvl .or. tr_pond_topo)
    case ('tr_iage');      v = merge(1, 0, tr_iage)
    case ('tr_FY');        v = merge(1, 0, tr_FY)
    case ('tr_lvl');       v = merge(1, 0, tr_lvl)
    case ('tr_pond_lvl');  v = merge(1, 0, tr_pond_lvl)
    case ('tr_pond_topo'); v = merge(1, 0, tr_pond_topo)
    case ('tr_pond_sealvl'); v = merge(1, 0, tr_pond_sealvl)
    case ('tr_aero');      v = merge(1, 0, tr_aero)
    case ('tr_fsd');       v = merge(1, 0, tr_fsd)
    case ('tr_iso');       v = merge(1, 0, tr_iso)
    case ('tr_snow');      v = merge(1, 0, tr_snow)
    case ('highfreq');     v = merge(1, 0, highfreq)
    case ('calc_strair');  v = merge(1, 0, calc_strair)
    case ('formdrag');     v = merge(1, 0, formdrag)
    case ('kstrength');    v = kstrength
    case ('ktherm');       v = ktherm
    case default;          v = -1
    end select
  end function icb_query_int

  !> Real Icepack parameters by name (physical constants); huge for an unknown name.
  function icb_query_real(cname) result(v) bind(C, name='icb_query_real')
    character(kind=c_char), intent(in) :: cname(*)
    real(c_double) :: v
    character(len=cll) :: name
    real(dbl) :: x
    call c2f(cname, name)
    x = huge(1.0_dbl)
    select case (trim(name))
    case ('rhoi');      call icepack_query_parameters(rhoi_out=x)
    case ('rhos');      call icepack_query_parameters(rhos_out=x)
    case ('rhow');      call icepack_query_parameters(rhow_out=x)
    case ('rhofresh');  call icepack_query_parameters(rhofresh_out=x)
    case ('dragio');    call icepack_query_parameters(dragio_out=x)
    case ('gravit');    call icepack_query_parameters(gravit_out=x)
    case ('puny');      call icepack_query_parameters(puny_out=x)
    case ('Lfresh');    call icepack_query_parameters(Lfresh_out=x)
    case ('cp_ice');    call icepack_query_parameters(cp_ice_out=x)
    case ('ice_ref_salinity'); call icepack_query_parameters(ice_ref_salinity_out=x)
    case ('hin_max_1'); x = hin_max(1)
    case ('hi_min');    call icepack_query_parameters(hi_min_out=x)
    case ('Pstar');     call icepack_query_parameters(Pstar_out=x)
    case ('Cstar');     call icepack_query_parameters(Cstar_out=x)
    end select
    v = x
  end function icb_query_real

  !> Tracer dependencies (Icepack conventions): depend(ntrcr), nstrata(ntrcr),
  !> strata(ntrcr*2, Fortran order), base(ntrcr*3, Fortran order).
  subroutine icb_tracer_meta(depend, nstrata, strata, base) bind(C, name='icb_tracer_meta')
    integer(c_int), intent(out) :: depend(ntrcr), nstrata(ntrcr), strata(ntrcr, 2)
    real(c_double), intent(out) :: base(ntrcr, 3)
    depend = trcr_depend
    nstrata = n_trcr_strata
    strata = nt_strata
    base = trcr_base
  end subroutine icb_tracer_meta

  ! ---------------------------------------------------------------------------------------------
  !> Write every Icepack parameter, tracer flag, size and index to a file (configuration check)
  subroutine icb_write_parameters(cpath) bind(C, name='icb_write_parameters')
    character(kind=c_char), intent(in) :: cpath(*)
    character(len=cll) :: path
    integer :: u
    call c2f(cpath, path)
    open(newunit=u, file=trim(path), status='replace', action='write')
    call icepack_write_parameters(u)
    call icepack_write_tracer_flags(u)
    call icepack_write_tracer_sizes(u)
    call icepack_write_tracer_indices(u)
    close(u)
  end subroutine icb_write_parameters

  ! ---------------------------------------------------------------------------------------------
  !> Sea freezing temperature (C) of salinity sss (ppt), with tfrz_option.
  function icb_freezing_temperature(s) result(t) bind(C, name='icb_freezing_temperature')
    real(c_double), value, intent(in) :: s
    real(c_double) :: t
    t = icepack_sea_freezing_temperature(s)
  end function icb_freezing_temperature

  !> Mushy-layer temperature of a layer enthalpy q and salinity s (ktherm = 2)
  function icb_mushy_temperature(q, s) result(t) bind(C, name='icb_mushy_temperature')
    real(c_double), value, intent(in) :: q, s
    real(c_double) :: t
    t = icepack_mushy_temperature_mush(q, s)
  end function icb_mushy_temperature

  !> Mushy-layer enthalpy of a temperature t and salinity s (ktherm = 2)
  function icb_mushy_enthalpy(t, s) result(q) bind(C, name='icb_mushy_enthalpy')
    real(c_double), value, intent(in) :: t, s
    real(c_double) :: q
    q = icepack_enthalpy_mush(t, s)
  end function icb_mushy_enthalpy

  !> Category bounds hin_max(0:ncat)
  subroutine icb_category_bounds(h) bind(C, name='icb_category_bounds')
    real(c_double), intent(out) :: h(0:ncat)
    h = hin_max
  end subroutine icb_category_bounds

  !> Skip the Icepack calls of the columns without ice (1, the default) or not (0).
  subroutine icb_set_skip_empty(flag) bind(C, name='icb_set_skip_empty')
    integer(c_int), value, intent(in) :: flag
    skip_empty = flag /= 0
  end subroutine icb_set_skip_empty

  !> No ice and no snow in any category: the thermodynamics (prep_radiation, therm1, therm2)
  !> leaves such a column unchanged unless the ocean can freeze (frzmlt > 0), its ice strength
  !> is zero, and ridging has nothing to ridge.
  logical function column_empty(i)
    integer, intent(in) :: i
    integer :: n
    column_empty = skip_empty
    if (.not. skip_empty) return
    do n = 1, ncat
      if (aicen(n, i) /= 0 .or. vicen(n, i) /= 0 .or. vsnon(n, i) /= 0) then
        column_empty = .false.
        return
      endif
    enddo
  end function column_empty

  !> Tracers of a column without ice as Icepack's clean-up leaves them
  !> (icepack_compute_tracers of empty categories: surface temperature Tf, the rest zero).
  subroutine reset_empty_tracers(i)
    integer, intent(in) :: i
    integer :: n
    real(dbl) :: zero_trcr(ntrcr)
    zero_trcr = 0
    do n = 1, ncat
      call icepack_compute_tracers(trcr_depend=trcr_depend, atrcrn=zero_trcr, &
           aicen=0.0_dbl, vicen=0.0_dbl, vsnon=0.0_dbl, trcr_base=trcr_base, &
           n_trcr_strata=n_trcr_strata, nt_strata=nt_strata, trcrn=trcrn(:, n, i), Tf=Tf(i))
    enddo
  end subroutine reset_empty_tracers

  !> The radiation of a column without ice above puny in any category (delta-Eddington):
  !> what icepack_step_radiation sets for it (zenith angle, zero category albedos and absorbed
  !> shortwave), without the call. False when the radiation is not delta-Eddington.
  logical function radiation_empty(i, yday, sec)
    integer, intent(in) :: i
    real(dbl), intent(in) :: yday, sec
    real(dbl) :: puny
    integer :: n
    radiation_empty = .false.
    if (.not. skip_empty .or. .not. calc_Tsfc .or. shortwave(1:4) /= 'dEdd') return
    call icepack_query_parameters(puny_out=puny)
    do n = 1, ncat
      if (aicen(n, i) > puny) return
    enddo
    radiation_empty = .true.
    call compute_coszen(tlat(i), tlon(i), yday, nint(sec), coszen(i))
    alvdrn(:, i) = 0; alidrn(:, i) = 0; alvdfn(:, i) = 0; alidfn(:, i) = 0
    fswsfcn(:, i) = 0; fswintn(:, i) = 0; fswthrun(:, i) = 0
    fswpenln(:, :, i) = 0; Iswabsn(:, :, i) = 0; Sswabsn(:, :, i) = 0
    apeffn(:, i) = 0; snowfracn(:, i) = 0
  end function radiation_empty

  !> Column whose Icepack call aborted in the last step (1-based), 0 if none.
  function icb_failed_column() result(i) bind(C, name='icb_failed_column')
    integer(c_int) :: i
    i = failed_column
  end function icb_failed_column

  ! ---------------------------------------------------------------------------------------------
  !> Aggregate the category state of every wet column (icepack_aggregate).
  function icb_aggregate() result(ierr) bind(C, name='icb_aggregate')
    integer(c_int) :: ierr
    integer :: i
    ierr = 0
    failed_column = 0
    !$omp parallel do schedule(static) private(i)
    do i = 1, ncol
      if (.not. tmask(i)) cycle
      call icepack_aggregate(trcrn=trcrn(:, :, i), aicen=aicen(:, i), vicen=vicen(:, i), &
           vsnon=vsnon(:, i), trcr=trcr(:, i), aice=aice(i), vice=vice(i), vsno=vsno(i), &
           aice0=aice0(i), trcr_depend=trcr_depend, trcr_base=trcr_base, &
           n_trcr_strata=n_trcr_strata, nt_strata=nt_strata, Tf=Tf(i))
      call column_check(i)
    enddo
    !$omp end parallel do
    call icepack_warnings_flush(6)
    if (failed_column > 0) ierr = 1
  end function icb_aggregate

  !> Initial state of the columns, once the state arrays are filled: aggregation and Tf.
  function icb_init_columns() result(ierr) bind(C, name='icb_init_columns')
    integer(c_int) :: ierr
    integer :: i
    do i = 1, ncol
      Tf(i) = icepack_sea_freezing_temperature(sss(i))
    enddo
    ierr = icb_aggregate()
    aice_init = aice
  end function icb_init_columns

  ! ---------------------------------------------------------------------------------------------
  !> Radiation at initialisation (icedrv init_shortwave): albedos and absorbed shortwave of the
  !> current state, without changing the state. restart = 1 keeps scale_factor (read from the
  !> restart), 0 recomputes it.
  function icb_init_shortwave(dt, yday, sec, restart) result(ierr) &
      bind(C, name='icb_init_shortwave')
    real(c_double), value, intent(in) :: dt, yday, sec
    integer(c_int), value, intent(in) :: restart
    integer(c_int) :: ierr
    integer :: i
    ierr = 0
    failed_column = 0
    fswpenln = 0; Iswabsn = 0; Sswabsn = 0
    alvdf = 0; alidf = 0; alvdr = 0; alidr = 0; alvdr_ai = 0; alidr_ai = 0
    alvdf_ai = 0; alidf_ai = 0; albice = 0; albsno = 0; albpnd = 0; snowfrac = 0
    apeff_ai = 0; alvdrn = 0; alidrn = 0; alvdfn = 0; alidfn = 0; fswsfcn = 0; fswintn = 0
    fswthrun = 0; fswthrun_vdr = 0; fswthrun_vdf = 0; fswthrun_idr = 0; fswthrun_idf = 0
    !$omp parallel do schedule(static) private(i)
    do i = 1, ncol
      if (.not. tmask(i)) cycle
      call radiation_column(i, dt, yday, sec, .true.)
      call column_check(i)
    enddo
    !$omp end parallel do
    call albedo_aggregate(restart == 0)
    call icepack_warnings_flush(6)
    if (failed_column > 0) ierr = 1
  end function icb_init_shortwave

  ! ---------------------------------------------------------------------------------------------
  !> Reset the per-step fluxes and diagnostics (icedrv init_flux_atm_ocn, init_history_therm,
  !> init_history_dyn).
  subroutine icb_reset_fluxes() bind(C, name='icb_reset_fluxes')
    real(dbl) :: vonkar, zref, iceruf, dragio
    call icepack_query_parameters(vonkar_out=vonkar, zref_out=zref, iceruf_out=iceruf, &
         dragio_out=dragio)
    strairxT = 0; strairyT = 0; fsens = 0; flat = 0; fswabs = 0; flwout = 0; evap = 0
    evaps = 0; evapi = 0; Tref = 0; Qref = 0; Uref = 0
    fresh = 0; fsalt = 0; fhocn = 0; fswthru = 0; fswthru_vdr = 0; fswthru_vdf = 0
    fswthru_idr = 0; fswthru_idf = 0
    fsurf = 0; fcondtop = 0; fcondbot = 0; congel = 0; frazil = 0; snoice = 0; dsnow = 0
    meltt = 0; melts = 0; meltb = 0; meltl = 0
    fsurfn = 0; fcondtopn = 0; fcondbotn = 0; flatn = 0; fsensn = 0; fpond = 0
    fresh_ai = 0; fsalt_ai = 0; fhocn_ai = 0; fswthru_ai = 0
    albice = 0; albsno = 0; albpnd = 0; apeff_ai = 0; snowfrac = 0; frazil_diag = 0
    Cdn_ocn = dragio
    Cdn_atm = (vonkar / log(zref / iceruf)) * (vonkar / log(zref / iceruf))
    dardg1dt = 0; dardg2dt = 0; dvirdgdt = 0; krdgn = 1; aparticn = 0; aredistn = 0
    vredistn = 0; dardg1ndt = 0; dardg2ndt = 0; dvirdgndt = 0; araftn = 0; vraftn = 0
  end subroutine icb_reset_fluxes

  ! ---------------------------------------------------------------------------------------------
  !> Thermodynamics of one time step: prep_radiation, step_therm1, step_therm2, aggregate.
  function icb_step_thermo(dt, yday) result(ierr) bind(C, name='icb_step_thermo')
    real(c_double), value, intent(in) :: dt, yday
    integer(c_int) :: ierr
    integer :: i, n
    logical :: prescribed_ice
    real(dbl) :: aerosno(max(n_aero, 1), 2, ncat), aeroice(max(n_aero, 1), 2, ncat)
    real(dbl) :: isosno(max(n_iso, 1), ncat), isoice(max(n_iso, 1), ncat)
    real(dbl) :: rsnwn(nslyr, ncat), smicen(nslyr, ncat), smliqn(nslyr, ncat)
    real(dbl) :: Qa_iso(max(n_iso, 1)), Qref_iso(max(n_iso, 1)), fiso_atm(max(n_iso, 1))
    real(dbl) :: fiso_ocn(max(n_iso, 1)), fiso_evap(max(n_iso, 1))
    real(dbl) :: faero_atm(max(n_aero, 1)), faero_ocn(max(n_aero, 1))
    real(dbl) :: flux_bio(max(nbtrcr, 1)), ocean_bio(max(nbtrcr, 1))
    real(dbl) :: afsdn(nfsd, ncat)
    real(dbl) :: wave_sig_ht, wave_spectrum(1), wavefreq(1), dwavefreq(1)
    real(dbl) :: d_afsd_latg(nfsd), d_afsd_newi(nfsd), d_afsd_latm(nfsd), d_afsd_weld(nfsd)
    real(dbl) :: HDO_ocn, H2_16O_ocn, H2_18O_ocn
    ierr = 0
    failed_column = 0
    prescribed_ice = .false.

    !$omp parallel do schedule(dynamic, 64) private(i, n, aerosno, aeroice, isosno, isoice, &
    !$omp   rsnwn, smicen, smliqn, Qa_iso, Qref_iso, fiso_atm, fiso_ocn, fiso_evap, &
    !$omp   faero_atm, faero_ocn, flux_bio, ocean_bio, afsdn, wave_sig_ht, wave_spectrum, &
    !$omp   wavefreq, dwavefreq, d_afsd_latg, d_afsd_newi, d_afsd_latm, d_afsd_weld, &
    !$omp   HDO_ocn, H2_16O_ocn, H2_18O_ocn)
    do i = 1, ncol
      if (.not. tmask(i)) cycle
      if (frzmlt(i) <= 0 .and. column_empty(i)) then
        ! what prep_radiation and the start of therm1 set; nothing else changes
        if (calc_Tsfc) scale_factor(i) = 1
        call reset_empty_tracers(i)
        aice_init(i) = aice(i)
        aicen_init(:, i) = aicen(:, i)
        vicen_init(:, i) = vicen(:, i)
        vsnon_init(:, i) = vsnon(:, i)
        cycle
      endif
      aerosno = 0; aeroice = 0; isosno = 0; isoice = 0
      rsnwn = 0; smicen = 0; smliqn = 0
      Qa_iso = 0; Qref_iso = 0; fiso_atm = 0; fiso_ocn = 0; fiso_evap = 0
      faero_atm = 0; faero_ocn = 0; flux_bio = 0; ocean_bio = 0; afsdn = 0
      wave_sig_ht = 0; wave_spectrum = 0; wavefreq = 0; dwavefreq = 0
      HDO_ocn = 0; H2_16O_ocn = 0; H2_18O_ocn = 0

      ! prep_radiation
      if (calc_Tsfc) then
        call icepack_prep_radiation(aice=aice(i), aicen=aicen(:, i), &
             swvdr=swvdr(i), swvdf=swvdf(i), swidr=swidr(i), swidf=swidf(i), &
             alvdr_ai=alvdr_ai(i), alvdf_ai=alvdf_ai(i), &
             alidr_ai=alidr_ai(i), alidf_ai=alidf_ai(i), scale_factor=scale_factor(i), &
             fswsfcn=fswsfcn(:, i), fswintn=fswintn(:, i), fswthrun=fswthrun(:, i), &
             fswthrun_vdr=fswthrun_vdr(:, i), fswthrun_vdf=fswthrun_vdf(:, i), &
             fswthrun_idr=fswthrun_idr(:, i), fswthrun_idf=fswthrun_idf(:, i), &
             fswpenln=fswpenln(:, :, i), Sswabsn=Sswabsn(:, :, i), Iswabsn=Iswabsn(:, :, i))
        if (column_failed(i)) cycle
      endif

      ! step_therm1
      aice_init(i) = aice(i)
      do n = 1, ncat
        aicen_init(n, i) = aicen(n, i)
        vicen_init(n, i) = vicen(n, i)
        vsnon_init(n, i) = vsnon(n, i)
      enddo
      call tl_set_column(i)
      call icepack_step_therm1(dt=dt, &
           aicen_init=aicen_init(:, i), vicen_init=vicen_init(:, i), &
           vsnon_init=vsnon_init(:, i), &
           aice=aice(i), aicen=aicen(:, i), vice=vice(i), vicen=vicen(:, i), &
           vsno=vsno(i), vsnon=vsnon(:, i), uvel=uvelT(i), vvel=vvelT(i), &
           Tsfc=trcrn(nt_Tsfc, :, i), &
           zqsn=trcrn(nt_qsno:nt_qsno + nslyr - 1, :, i), &
           zqin=trcrn(nt_qice:nt_qice + nilyr - 1, :, i), &
           zSin=trcrn(nt_sice:nt_sice + nilyr - 1, :, i), &
           alvl=trcrn(nt_alvl, :, i), vlvl=trcrn(nt_vlvl, :, i), &
           apnd=trcrn(nt_apnd, :, i), hpnd=trcrn(nt_hpnd, :, i), &
           ipnd=trcrn(nt_ipnd, :, i), iage=trcrn(nt_iage, :, i), FY=trcrn(nt_FY, :, i), &
           rsnwn=rsnwn, smicen=smicen, smliqn=smliqn, &
           aerosno=aerosno, aeroice=aeroice, isosno=isosno, isoice=isoice, &
           uatm=uatm(i), vatm=vatm(i), wind=wind(i), zlvl=zlvl(i), &
           Qa=Qa(i), rhoa=rhoa(i), Qa_iso=Qa_iso, &
           Tair=Tair(i), Tref=Tref(i), Qref=Qref(i), Uref=Uref(i), Qref_iso=Qref_iso, &
           Cdn_atm_ratio=Cdn_atm_ratio(i), Cdn_ocn=Cdn_ocn(i), &
           Cdn_ocn_skin=Cdn_ocn_skin(i), Cdn_ocn_floe=Cdn_ocn_floe(i), &
           Cdn_ocn_keel=Cdn_ocn_keel(i), Cdn_atm=Cdn_atm(i), &
           Cdn_atm_skin=Cdn_atm_skin(i), Cdn_atm_floe=Cdn_atm_floe(i), &
           Cdn_atm_pond=Cdn_atm_pond(i), Cdn_atm_rdg=Cdn_atm_rdg(i), &
           hfreebd=hfreebd(i), hkeel=hkeel(i), hdraft=hdraft(i), hridge=hridge(i), &
           distrdg=distrdg(i), dkeel=dkeel(i), lfloe=lfloe(i), dfloe=dfloe(i), &
           strax=strax(i), stray=stray(i), strairxT=strairxT(i), strairyT=strairyT(i), &
           potT=potT(i), sst=sst(i), sss=sss(i), Tf=Tf(i), &
           strocnxT=strocnxT(i), strocnyT=strocnyT(i), &
           fbot=fbot(i), frzmlt=frzmlt(i), Tbot=Tbot(i), Tsnice=Tsnice(i), &
           rsiden=rsiden(:, i), wlat=wlat(i), &
           fsnow=fsnow(i), frain=frain(i), fpond=fpond(i), fsloss=fsloss(i), &
           fsurf=fsurf(i), fsurfn=fsurfn(:, i), &
           fcondtop=fcondtop(i), fcondtopn=fcondtopn(:, i), &
           fcondbot=fcondbot(i), fcondbotn=fcondbotn(:, i), &
           fswsfcn=fswsfcn(:, i), fswintn=fswintn(:, i), fswthrun=fswthrun(:, i), &
           fswthrun_vdr=fswthrun_vdr(:, i), fswthrun_vdf=fswthrun_vdf(:, i), &
           fswthrun_idr=fswthrun_idr(:, i), fswthrun_idf=fswthrun_idf(:, i), &
           fswabs=fswabs(i), flwout=flwout(i), flw=flw(i), &
           fsens=fsens(i), fsensn=fsensn(:, i), flat=flat(i), flatn=flatn(:, i), &
           fresh=fresh(i), fsalt=fsalt(i), fhocn=fhocn(i), &
           fswthru=fswthru(i), fswthru_vdr=fswthru_vdr(i), fswthru_vdf=fswthru_vdf(i), &
           fswthru_idr=fswthru_idr(i), fswthru_idf=fswthru_idf(i), &
           flatn_f=flatn_f(:, i), fsensn_f=fsensn_f(:, i), fsurfn_f=fsurfn_f(:, i), &
           fcondtopn_f=fcondtopn_f(:, i), &
           faero_atm=faero_atm, faero_ocn=faero_ocn, &
           fiso_atm=fiso_atm, fiso_ocn=fiso_ocn, fiso_evap=fiso_evap, &
           HDO_ocn=HDO_ocn, H2_16O_ocn=H2_16O_ocn, H2_18O_ocn=H2_18O_ocn, &
           Sswabsn=Sswabsn(:, :, i), Iswabsn=Iswabsn(:, :, i), &
           evap=evap(i), evaps=evaps(i), evapi=evapi(i), &
           dhsn=dhsn(:, i), ffracn=ffracn(:, i), &
           meltt=meltt(i), melttn=melttn(:, i), meltb=meltb(i), meltbn=meltbn(:, i), &
           melts=melts(i), meltsn=meltsn(:, i), congel=congel(i), congeln=congeln(:, i), &
           snoice=snoice(i), snoicen=snoicen(:, i), dsnow=dsnow(i), dsnown=dsnown(:, i), &
           meltsliqn=meltsliqn(:, i), afsdn=afsdn, &
           lmask_n=lmask_n(i), lmask_s=lmask_s(i), &
           mlt_onset=mlt_onset(i), frz_onset=frz_onset(i), &
           yday=yday, prescribed_ice=prescribed_ice)
      if (column_failed(i)) cycle

      ! step_therm2, as icepack_step_therm2 runs it for this model's options (no FSD, no
      ! isotopes, no biogeochemistry), one step at a time so that the column physics TL can
      ! record the state that enters add_new_ice and lateral_melt
      call therm2_column(i, dt, yday, faero_ocn, fiso_ocn, flux_bio, ocean_bio, HDO_ocn, &
           H2_16O_ocn, H2_18O_ocn, wave_sig_ht, wave_spectrum, wavefreq, dwavefreq, &
           d_afsd_latg, d_afsd_newi, d_afsd_latm)
      if (column_failed(i)) cycle

      ! update_state
      call icepack_aggregate(trcrn=trcrn(:, :, i), aicen=aicen(:, i), vicen=vicen(:, i), &
           vsnon=vsnon(:, i), trcr=trcr(:, i), aice=aice(i), vice=vice(i), vsno=vsno(i), &
           aice0=aice0(i), trcr_depend=trcr_depend, trcr_base=trcr_base, &
           n_trcr_strata=n_trcr_strata, nt_strata=nt_strata, Tf=Tf(i))
      call column_check(i)
    enddo
    !$omp end parallel do
    call tl_end_substep(dt)
    call icepack_warnings_flush(6)
    if (failed_column > 0) ierr = 1
  end function icb_step_thermo

  ! ---------------------------------------------------------------------------------------------
  !> icepack_step_therm2 of column i, step by step (the same calls with the same arguments, in
  !> the same order; the M1 tests against icedrv check it bit for bit)
  subroutine therm2_column(i, dt, yday, faero_ocn, fiso_ocn, flux_bio, ocean_bio, HDO_ocn, &
       H2_16O_ocn, H2_18O_ocn, wave_sig_ht, wave_spectrum, wavefreq, dwavefreq, &
       d_afsd_latg, d_afsd_newi, d_afsd_latm)
    integer, intent(in) :: i
    real(dbl), intent(in) :: dt, yday
    real(dbl), intent(inout) :: faero_ocn(:), fiso_ocn(:), flux_bio(:), ocean_bio(:)
    real(dbl), intent(in) :: HDO_ocn, H2_16O_ocn, H2_18O_ocn, wave_sig_ht
    real(dbl), intent(in) :: wave_spectrum(:), wavefreq(:), dwavefreq(:)
    real(dbl), intent(inout) :: d_afsd_latg(:), d_afsd_newi(:), d_afsd_latm(:)

    fresh(i) = fresh(i) + frain(i) * aice(i)
    flux_bio(1:nbtrcr) = 0
    call aggregate_area(aicen(:, i), aice(i), aice0(i))
    if (column_failed(i)) return
    if (ip_kitd == 1) then
      if (aice(i) > puny_b()) then
        call tl_record_itd(i, aicen_init(:, i), vicen_init(:, i), aicen(:, i), vicen(:, i), &
             vsnon(:, i), trcrn(:, :, i), Tf(i))
        call linear_itd(hin_max, trcr_depend, trcr_base, n_trcr_strata, nt_strata, &
             aicen_init(:, i), vicen_init(:, i), aicen(:, i), trcrn(:, :, i), vicen(:, i), &
             vsnon(:, i), aice(i), aice0(i), fpond(i), Tf(i))
        if (column_failed(i)) return
      endif
    endif
    call tl_record(i, aicen(:, i), vicen(:, i), trcrn(:, :, i), aice0(i), aice(i), frzmlt(i), &
         sss(i), Tf(i), rsiden(:, i))
    call add_new_ice(dt, hin_max, ip_ktherm, aicen(:, i), trcrn(:, :, i), vicen(:, i), &
         aice0(i), aice(i), frzmlt(i), frazil(i), frz_onset(i), yday, fresh(i), fsalt(i), &
         Tf(i), sss(i), salinz(:, i), ip_phi_init, ip_dSin0_frazil, flux_bio(1:nbtrcr), &
         ocean_bio(1:nbtrcr), frazil_diag(i), fiso_ocn, HDO_ocn, H2_16O_ocn, H2_18O_ocn, &
         wave_sig_ht, wave_spectrum, wavefreq, dwavefreq, d_afsd_latg, d_afsd_newi)
    if (column_failed(i)) return
    call lateral_melt(dt, fpond(i), fresh(i), fsalt(i), fhocn(i), faero_ocn, fiso_ocn, &
         rsiden(:, i), meltl(i), wlat(i), aicen(:, i), vicen(:, i), vsnon(:, i), &
         trcrn(:, :, i), flux_bio(1:nbtrcr), d_afsd_latm)
    if (column_failed(i)) return
    if (ncat == 1) then
      call reduce_area(hin_max(0), aicen(1, i), vicen(1, i), aicen_init(1, i), vicen_init(1, i))
      if (column_failed(i)) return
    endif
    call cleanup_itd(dt, hin_max, aicen(:, i), trcrn(1:ntrcr, :, i), vicen(:, i), vsnon(:, i), &
         aice0(i), aice(i), tr_aero, tr_pond_topo, first_ice(:, i), trcr_depend, trcr_base, &
         n_trcr_strata, nt_strata, fpond(i), fresh(i), fsalt(i), fhocn(i), faero_ocn, &
         fiso_ocn, flux_bio(1:nbtrcr), Tf(i))
  end subroutine therm2_column

  !> For the tests of the column physics TL: Icepack's add_new_ice then lateral_melt on one column
  !> (a, v, vs (ncat), trc (ntrcr, ncat)), aice and aice0 aggregated from a, with the given
  !> forcing; the fluxes are dropped
  subroutine icb_tl_nl_column(dt, frzmlt_in, sss_in, Tf_in, rside_in, a, v, vs, trc) &
       bind(C, name='icb_tl_nl_column')
    real(c_double), value, intent(in) :: dt, frzmlt_in, sss_in, Tf_in
    real(c_double), intent(in) :: rside_in(ncat)
    real(c_double), intent(inout) :: a(ncat), v(ncat), vs(ncat), trc(ntrcr, ncat)
    real(dbl) :: ai, ai0, frz, frzd, fonset, fr, fs, fh, fp, ml, sal(nilyr + 1)
    real(dbl) :: faero(max(n_aero, 1)), fiso(max(n_iso, 1)), fbio(max(nbtrcr, 1))
    real(dbl) :: obio(max(nbtrcr, 1)), wsp(1), wfr(1), dwfr(1)
    real(dbl) :: dlatg(nfsd), dnewi(nfsd), dlatm(nfsd)
    call aggregate_area(a, ai, ai0)
    frz = 0; frzd = 0; fonset = 0; fr = 0; fs = 0; fh = 0; fp = 0; ml = 0; sal = 0
    faero = 0; fiso = 0; fbio = 0; obio = 0; wsp = 0; wfr = 0; dwfr = 0
    call add_new_ice(dt, hin_max, ip_ktherm, a, trc, v, ai0, ai, frzmlt_in, frz, fonset, 0.0_dbl, &
         fr, fs, Tf_in, sss_in, sal, ip_phi_init, ip_dSin0_frazil, fbio(1:nbtrcr), &
         obio(1:nbtrcr), frzd, fiso, 0.0_dbl, 0.0_dbl, 0.0_dbl, 0.0_dbl, wsp, wfr, dwfr, &
         dlatg, dnewi)
    call lateral_melt(dt, fp, fr, fs, fh, faero, fiso, rside_in, ml, 0.0_dbl, a, v, vs, trc, &
         fbio(1:nbtrcr), dlatm)
  end subroutine icb_tl_nl_column

  !> For the tests of linear_itd's TL: Icepack's linear_itd on one column (a, v, vs (ncat),
  !> trc (ntrcr, ncat)) given the areas and volumes before the thermodynamics; 1 if it aborted
  integer(c_int) function icb_itd_nl_column(ai, vi, a, v, vs, trc, Tf_in) &
       bind(C, name='icb_itd_nl_column')
    real(c_double), intent(in) :: ai(ncat), vi(ncat)
    real(c_double), intent(inout) :: a(ncat), v(ncat), vs(ncat), trc(ntrcr, ncat)
    real(c_double), value, intent(in) :: Tf_in
    real(dbl) :: aic, aic0, fp
    fp = 0
    call aggregate_area(a, aic, aic0)
    call linear_itd(hin_max, trcr_depend, trcr_base, n_trcr_strata, nt_strata, ai, vi, a, trc, &
         v, vs, aic, aic0, fp, Tf_in)
    icb_itd_nl_column = 0
    if (icepack_warnings_aborted()) then
      icb_itd_nl_column = 1
      call icepack_warnings_flush(6)
      call icepack_warnings_setabort(.false.)
    endif
  end function icb_itd_nl_column

  real(dbl) function puny_b()
    call icepack_query_parameters(puny_out=puny_b)
  end function puny_b

  ! ---------------------------------------------------------------------------------------------
  !> Ice strength (N/m) of every wet column (icepack_ice_strength, kstrength from ice_in).
  function icb_strength() result(ierr) bind(C, name='icb_strength')
    integer(c_int) :: ierr
    integer :: i
    ierr = 0
    failed_column = 0
    !$omp parallel do schedule(static) private(i)
    do i = 1, ncol
      strength(i) = 0
      if (.not. tmask(i) .or. column_empty(i)) cycle
      call icepack_ice_strength(aice=aice(i), vice=vice(i), aice0=aice0(i), &
           aicen=aicen(:, i), vicen=vicen(:, i), strength=strength(i))
      call column_check(i)
    enddo
    !$omp end parallel do
    call icepack_warnings_flush(6)
    if (failed_column > 0) ierr = 1
  end function icb_strength

  ! ---------------------------------------------------------------------------------------------
  !> Ridging with the convergence and shear rates in rdg_conv, rdg_shear (1/s), then aggregate.
  function icb_step_ridge(dt, ndtd) result(ierr) bind(C, name='icb_step_ridge')
    real(c_double), value, intent(in) :: dt
    integer(c_int), value, intent(in) :: ndtd
    integer(c_int) :: ierr
    integer :: i
    real(dbl) :: faero_ocn(max(n_aero, 1)), fiso_ocn(max(n_iso, 1)), flux_bio(max(nbtrcr, 1))
    ierr = 0
    failed_column = 0
    !$omp parallel do schedule(dynamic, 64) private(i, faero_ocn, fiso_ocn, flux_bio)
    do i = 1, ncol
      if (.not. tmask(i)) cycle
      if (column_empty(i)) then
        call reset_empty_tracers(i)
        cycle
      endif
      faero_ocn = 0; fiso_ocn = 0; flux_bio = 0
      call icepack_step_ridge(dt=dt, ndtd=ndtd, hin_max=hin_max, &
           rdg_conv=rdg_conv(i), rdg_shear=rdg_shear(i), &
           aicen=aicen(:, i), trcrn=trcrn(:, :, i), vicen=vicen(:, i), vsnon=vsnon(:, i), &
           aice0=aice0(i), trcr_depend=trcr_depend, trcr_base=trcr_base, &
           n_trcr_strata=n_trcr_strata, nt_strata=nt_strata, &
           dardg1dt=dardg1dt(i), dardg2dt=dardg2dt(i), dvirdgdt=dvirdgdt(i), &
           opening=opening(i), fpond=fpond(i), fresh=fresh(i), fhocn=fhocn(i), &
           faero_ocn=faero_ocn, fiso_ocn=fiso_ocn, &
           aparticn=aparticn(:, i), krdgn=krdgn(:, i), &
           aredistn=aredistn(:, i), vredistn=vredistn(:, i), &
           dardg1ndt=dardg1ndt(:, i), dardg2ndt=dardg2ndt(:, i), &
           dvirdgndt=dvirdgndt(:, i), araftn=araftn(:, i), vraftn=vraftn(:, i), &
           aice=aice(i), fsalt=fsalt(i), first_ice=first_ice(:, i), &
           flux_bio=flux_bio(1:nbtrcr), Tf=Tf(i))
      if (column_failed(i)) cycle
      call icepack_aggregate(trcrn=trcrn(:, :, i), aicen=aicen(:, i), vicen=vicen(:, i), &
           vsnon=vsnon(:, i), trcr=trcr(:, i), aice=aice(i), vice=vice(i), vsno=vsno(i), &
           aice0=aice0(i), trcr_depend=trcr_depend, trcr_base=trcr_base, &
           n_trcr_strata=n_trcr_strata, nt_strata=nt_strata, Tf=Tf(i))
      call column_check(i)
    enddo
    !$omp end parallel do
    call icepack_warnings_flush(6)
    if (failed_column > 0) ierr = 1
  end function icb_step_ridge

  ! ---------------------------------------------------------------------------------------------
  !> Radiation (icedrv step_radiation) then coupling_prep (albedos, scale_factor), with the
  !> calendar day and second of the end of the time step.
  function icb_step_radiation(dt, yday, sec) result(ierr) bind(C, name='icb_step_radiation')
    real(c_double), value, intent(in) :: dt, yday, sec
    integer(c_int) :: ierr
    integer :: i
    ierr = 0
    failed_column = 0
    !$omp parallel do schedule(dynamic, 64) private(i)
    do i = 1, ncol
      if (.not. tmask(i)) cycle
      if (radiation_empty(i, yday, sec)) cycle
      call radiation_column(i, dt, yday, sec, .false.)
      call column_check(i)
    enddo
    !$omp end parallel do
    frzmlt_init = frzmlt
    call albedo_aggregate(.true.)
    fresh_ai = fresh
    fsalt_ai = fsalt
    fhocn_ai = fhocn
    fswthru_ai = fswthru
    call icepack_warnings_flush(6)
    if (failed_column > 0) ierr = 1
  end function icb_step_radiation

  subroutine radiation_column(i, dt, yday, sec, initonly)
    integer, intent(in) :: i
    real(dbl), intent(in) :: dt, yday, sec
    logical, intent(in) :: initonly
    real(dbl) :: fbri(ncat), rsnow(nslyr, ncat), ztrcr_sw(max(nbtrcr_sw, 1), ncat)
    real(dbl) :: aeron(max(4 * n_aero, 1), ncat), bgcNn(1, ncat), zaeron(1, ncat)
    fbri = 0; rsnow = 0; ztrcr_sw = 0; aeron = 0; bgcNn = 0; zaeron = 0
    call icepack_step_radiation(dt=dt, fbri=fbri, &
         aicen=aicen(:, i), vicen=vicen(:, i), vsnon=vsnon(:, i), &
         Tsfcn=trcrn(nt_Tsfc, :, i), alvln=trcrn(nt_alvl, :, i), &
         apndn=trcrn(nt_apnd, :, i), hpndn=trcrn(nt_hpnd, :, i), &
         ipndn=trcrn(nt_ipnd, :, i), &
         aeron=aeron(1:4 * n_aero, :), bgcNn=bgcNn(1:0, :), zaeron=zaeron(1:0, :), &
         trcrn_bgcsw=ztrcr_sw(1:nbtrcr_sw, :), &
         TLAT=tlat(i), TLON=tlon(i), sec=nint(sec), yday=yday, &
         swvdr=swvdr(i), swvdf=swvdf(i), swidr=swidr(i), swidf=swidf(i), &
         coszen=coszen(i), fsnow=fsnow(i), &
         alvdrn=alvdrn(:, i), alvdfn=alvdfn(:, i), alidrn=alidrn(:, i), alidfn=alidfn(:, i), &
         fswsfcn=fswsfcn(:, i), fswintn=fswintn(:, i), fswthrun=fswthrun(:, i), &
         fswthrun_vdr=fswthrun_vdr(:, i), fswthrun_vdf=fswthrun_vdf(:, i), &
         fswthrun_idr=fswthrun_idr(:, i), fswthrun_idf=fswthrun_idf(:, i), &
         fswpenln=fswpenln(:, :, i), Sswabsn=Sswabsn(:, :, i), Iswabsn=Iswabsn(:, :, i), &
         albicen=albicen(:, i), albsnon=albsnon(:, i), albpndn=albpndn(:, i), &
         apeffn=apeffn(:, i), snowfracn=snowfracn(:, i), &
         dhsn=dhsn(:, i), ffracn=ffracn(:, i), rsnow=rsnow, &
         l_print_point=.false., initonly=initonly)
  end subroutine radiation_column

  !> Grid-cell albedos from the category albedos (icedrv coupling_prep / init_shortwave).
  subroutine albedo_aggregate(set_scale_factor)
    logical, intent(in) :: set_scale_factor
    integer :: i, n
    real(dbl) :: puny, netsw
    call icepack_query_parameters(puny_out=puny)
    do i = 1, ncol
      alvdf(i) = 0; alidf(i) = 0; alvdr(i) = 0; alidr(i) = 0
      albice(i) = 0; albsno(i) = 0; albpnd(i) = 0; apeff_ai(i) = 0; snowfrac(i) = 0
      do n = 1, ncat
        if (aicen(n, i) > puny) then
          alvdf(i) = alvdf(i) + alvdfn(n, i) * aicen(n, i)
          alidf(i) = alidf(i) + alidfn(n, i) * aicen(n, i)
          alvdr(i) = alvdr(i) + alvdrn(n, i) * aicen(n, i)
          alidr(i) = alidr(i) + alidrn(n, i) * aicen(n, i)
          netsw = swvdr(i) + swidr(i) + swvdf(i) + swidf(i)
          if (netsw > puny) then
            albice(i) = albice(i) + albicen(n, i) * aicen(n, i)
            albsno(i) = albsno(i) + albsnon(n, i) * aicen(n, i)
            albpnd(i) = albpnd(i) + albpndn(n, i) * aicen(n, i)
          endif
          apeff_ai(i) = apeff_ai(i) + apeffn(n, i) * aicen(n, i)
          snowfrac(i) = snowfrac(i) + snowfracn(n, i) * aicen(n, i)
        endif
      enddo
      alvdf_ai(i) = alvdf(i)
      alidf_ai(i) = alidf(i)
      alvdr_ai(i) = alvdr(i)
      alidr_ai(i) = alidr(i)
      if (set_scale_factor) then
        scale_factor(i) = swvdr(i) * (1 - alvdr_ai(i)) + swvdf(i) * (1 - alvdf_ai(i)) &
                        + swidr(i) * (1 - alidr_ai(i)) + swidf(i) * (1 - alidf_ai(i))
      endif
    enddo
  end subroutine albedo_aggregate

  ! ---------------------------------------------------------------------------------------------
  ! Error handling: Icepack warnings are flushed to stdout; the first aborted column is kept.
  logical function check(where)
    character(len=*), intent(in) :: where
    call icepack_warnings_flush(6)
    check = icepack_warnings_aborted()
    if (check) write(*, *) 'icemodel icepack bridge: Icepack aborted in ', where
  end function check

  logical function column_failed(i)
    integer, intent(in) :: i
    column_failed = icepack_warnings_aborted()
    if (column_failed) call column_check(i)
  end function column_failed

  subroutine column_check(i)
    integer, intent(in) :: i
    if (icepack_warnings_aborted()) then
      !$omp critical (icb_fail)
      if (failed_column == 0 .or. i < failed_column) failed_column = i
      call icepack_warnings_flush(6)
      call icepack_warnings_clear()
      ! the abort flag is module state: without the reset, every later check of this process
      ! fails too (a perturbed run that aborts would end all the runs after it)
      call icepack_warnings_setabort(.false.)
      !$omp end critical (icb_fail)
    endif
  end subroutine column_check

  ! ---------------------------------------------------------------------------------------------
  ! Helpers
  subroutine c2f(c, f)
    character(kind=c_char), intent(in) :: c(*)
    character(len=*), intent(out) :: f
    integer :: k
    f = ' '
    do k = 1, len(f)
      if (c(k) == c_null_char) exit
      f(k:k) = c(k)
    enddo
  end subroutine c2f

  integer function ival(s)
    character(len=*), intent(in) :: s
    read(s, *) ival
  end function ival

  real(dbl) function rval(s)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: t
    integer :: k
    t = s
    do k = 1, len_trim(t)
      if (t(k:k) == 'd' .or. t(k:k) == 'D') t(k:k) = 'e'
    enddo
    read(t, *) rval
  end function rval

  logical function lval(s)
    character(len=*), intent(in) :: s
    read(s, *) lval
  end function lval

  function sval(s) result(r)
    character(len=*), intent(in) :: s
    character(len=cl) :: r
    integer :: a, b
    a = 1; b = len_trim(s)
    if (b >= 1) then
      if (s(1:1) == '''' .or. s(1:1) == '"') a = 2
      if (s(b:b) == '''' .or. s(b:b) == '"') b = b - 1
    endif
    r = s(a:b)
  end function sval

end module icemodel_icepack_bridge
