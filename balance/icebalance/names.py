"""JEDI variable names of the controls (categories n = 1..ncat) and their CICE / MOM6 restart
counterparts."""


def a(n):
    return f"sea_ice_category{n}_area_fraction"


def v(n):
    return f"sea_ice_category{n}_volume"


def vs(n):
    return f"sea_ice_snow_category{n}_volume"


def ts(n):
    return f"sea_ice_category{n}_surface_temperature"


def q(n):
    return f"sea_ice_category{n}_enthalpy"


def s(n):
    return f"sea_ice_category{n}_ice_salinity"


def qs(n):
    return f"sea_ice_snow_category{n}_enthalpy"


SST = "sea_water_potential_temperature"
SSS = "sea_water_salinity"
SSH = "sea_surface_height_above_geoid"


def ice_variables(ncat, nilyr):
    """(name, nlevels, restart variable(s), category index) of every ice control."""
    out = []
    for n in range(1, ncat + 1):
        out += [(a(n), 1, "aicen", n), (v(n), 1, "vicen", n), (vs(n), 1, "vsnon", n),
                (ts(n), 1, "Tsfcn", n),
                (q(n), nilyr, [f"qice{k:03d}" for k in range(1, nilyr + 1)], n),
                (s(n), nilyr, [f"sice{k:03d}" for k in range(1, nilyr + 1)], n),
                (qs(n), 1, "qsno001", n)]
    return out


OCEAN = [(SST, "Temp"), (SSS, "Salt")]
