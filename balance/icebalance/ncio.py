"""CICE and MOM6 restarts (and restart-format increments / standard deviations) to the node
fields of the balance: dict JEDI name -> float64 tensor [nnodes, nlevels] on the selected grid
cells, and back to 2-D maps."""
import netCDF4
import numpy as np
import torch

from . import names as nm


class Grid:
    """The MOM6 / CICE tracer grid and the cells (nodes) the balance is evaluated on."""

    def __init__(self, hgrid, topog, lat_min=40.0):
        with netCDF4.Dataset(hgrid) as g:
            self.lon = np.asarray(g["x"][1::2, 1::2])
            self.lat = np.asarray(g["y"][1::2, 1::2])
            self.clon = np.asarray(g["x"][0::2, 0::2])
            self.clat = np.asarray(g["y"][0::2, 0::2])
            ar = np.asarray(g["area"][:])
            self.area = ar[0::2, 0::2] + ar[1::2, 0::2] + ar[0::2, 1::2] + ar[1::2, 1::2]
        with netCDF4.Dataset(topog) as t:
            depth = np.asarray(t["depth"][:])
        self.ocean = depth > 0
        self.mask = self.ocean & (np.abs(self.lat) >= lat_min)
        self.idx = np.flatnonzero(self.mask.ravel())
        self.shape = self.lat.shape

    def subset(self, keep):
        """Keep the nodes where keep (bool array over the current nodes) is true."""
        self.idx = self.idx[np.asarray(keep, bool)]
        self.mask = np.zeros(self.shape, bool).ravel()
        self.mask[self.idx] = True
        self.mask = self.mask.reshape(self.shape)

    @property
    def nnodes(self):
        return self.idx.size

    def nodes(self, x2d):
        return np.asarray(x2d).reshape(-1)[self.idx]

    def map(self, x, fill=np.nan):
        out = np.full(self.shape[0] * self.shape[1], fill, dtype=float)
        out[self.idx] = np.asarray(x, dtype=float)
        return out.reshape(self.shape)


def read_cice(path, grid, ncat=5, nilyr=7, variables=None, zero_missing=False):
    """Ice fields (all controls) of a CICE restart (or a file in its format)."""
    out = {}
    with netCDF4.Dataset(path) as f:
        for name, nlev, rv, n in nm.ice_variables(ncat, nilyr):
            if variables is not None and name not in variables:
                continue
            cols = []
            for r in (rv if isinstance(rv, list) else [rv]):
                if r in f.variables:
                    cols.append(grid.nodes(np.asarray(f[r][n - 1], float)))
                elif zero_missing:
                    cols.append(np.zeros(grid.nnodes))
                else:
                    raise KeyError(f"{r} not in {path}")
            out[name] = torch.tensor(np.stack(cols, axis=1), dtype=torch.float64)
    return out


def read_mom6_surface(path, grid):
    """Top-level potential temperature and salinity of a MOM6 restart (SST, SSS), and a zero SSH
    field (the balance only needs the SSH increment)."""
    with netCDF4.Dataset(path) as f:
        sst = grid.nodes(np.asarray(f["Temp"][0, 0], float))
        sss = grid.nodes(np.asarray(f["Salt"][0, 0], float))
    t = lambda x: torch.tensor(x[:, None], dtype=torch.float64)  # noqa: E731
    return {nm.SST: t(sst), nm.SSS: t(sss), nm.SSH: t(np.zeros_like(sst))}
