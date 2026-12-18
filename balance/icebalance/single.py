"""K as one TorchBalance instance: one emulator per row of K (Weaver et al. 2005 layout).

Inside one TorchBalance block every Jacobian reads the unbalanced increment, so each row must carry
its full composite Jacobian d(full row)/d(unbalanced control). The chain of blocks.layout() (A, B,
F2, C, D, E, H1, H2, H3) stays the definition of K: a row's module holds the chain emulators of
that row's dependency cone and composes their Jacobians on the background, in chain order.

  IceRow.jac_physical(inputs, mask) -> [nnodes, 1, ninputs]

Column i is d(row)/d(input_i) minus the identity (SABER adds the unbalanced part itself), so
for the TorchBalance one-pass multiply, dx_full = dx_u + sum_i J_i dx_u[input_i], equals the
chained operator. Inputs that are background only get zero columns.
"""
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from . import blocks as bl

Key = Tuple[str, int]


class IceRow(nn.Module):
    input_names: List[str]
    input_levels: List[int]
    output_names: List[str]
    output_levels: List[int]
    sub_cols: List[List[int]]      # per sub-emulator: row-input column of each of its inputs
    sub_out: List[int]             # per sub-emulator: key index of its output
    sub_in: List[List[int]]        # per sub-emulator: key index of each wrt variable
    sub_jcol: List[List[int]]      # per sub-emulator: its own input column of each wrt variable
    block_end: List[int]           # sub-emulators [block_end[b-1], block_end[b]) form block b
    nkeys: int
    out_key: int
    in_key: List[int]              # key index of each row input (-1: not a key)

    def __init__(self, subs: List[nn.Module], meta, keys: List[Key], out: Key,
                 inputs: List[Key], block_end: List[int]):
        super().__init__()
        self.subs = nn.ModuleList(subs)
        names = [n for n, _ in inputs]
        if len(set(names)) != len(names):
            raise ValueError(f"row {out}: input names must be unique (SABER matches by name)")
        self.input_names = names
        self.input_levels = [lv for _, lv in inputs]
        self.output_names = [out[0]]
        self.output_levels = [out[1]]
        col = {k: i for i, k in enumerate(inputs)}
        kidx = {k: i for i, k in enumerate(keys)}
        self.sub_cols = [[col[k] for k in m["inputs"]] for m in meta]
        self.sub_out = [kidx[m["output"]] for m in meta]
        self.sub_in = [[kidx[k] for k in m["wrt"]] for m in meta]
        self.sub_jcol = [[m["inputs"].index(k) for k in m["wrt"]] for m in meta]
        self.block_end = list(block_end)
        self.nkeys = len(keys)
        self.out_key = kidx[out]
        self.in_key = [kidx.get(k, -1) for k in inputs]

    @torch.jit.export
    def jac_physical(self, inputs: torch.Tensor, mask_var: torch.Tensor) -> torch.Tensor:
        n = inputs.shape[0]
        nin = len(self.input_names)
        # sub-emulator Jacobians on the background, as SABER would compute them (float32 -> double)
        jacs: List[torch.Tensor] = []
        for i, sub in enumerate(self.subs):
            cols = torch.tensor(self.sub_cols[i], dtype=torch.long, device=inputs.device)
            x = inputs.index_select(1, cols)
            jacs.append(sub.jac_physical(x, mask_var)[:, 0, :].to(torch.float64))
        # D[key, col, node] = d(key)/d(row input col): identity at the start
        D = torch.zeros(self.nkeys, nin, n, dtype=torch.float64)
        for c in range(nin):
            k = self.in_key[c]
            if k >= 0:
                D[k, c, :] = 1.0
        start = 0
        for b in range(len(self.block_end)):
            end = self.block_end[b]
            src = D.clone()
            for i in range(start, end):
                o = self.sub_out[i]
                for j in range(len(self.sub_in[i])):
                    D[o] = D[o] + jacs[i][:, self.sub_jcol[i][j]].unsqueeze(0) * src[self.sub_in[i][j]]
            start = end
        J = D[self.out_key].clone()            # [nin, n]
        for c in range(nin):
            if self.in_key[c] == self.out_key:
                J[c] = J[c] - 1.0
        J = torch.where(torch.isfinite(J), J, torch.zeros_like(J))
        return J.transpose(0, 1).unsqueeze(1).to(torch.float32)

    def forward(self, inputs: torch.Tensor, mask_var: torch.Tensor) -> torch.Tensor:
        return self.jac_physical(inputs, mask_var)


class IceColumn(nn.Module):
    """The layer rows q_n(1..nilyr) of one category as one vertical emulator (output: all levels
    of q_n). SABER's vertical contract: the inputs are packed with all their levels, and
    jac_physical(inputs, mask, rows, cols) returns the requested (output level, packed column)
    entries. A one-level input (a, vi, vs, Ts) is broadcast to every layer (TorchBalance's
    one-level -> column case); the ice salinity S_n is level-diagonal (E)."""
    input_names: List[str]
    output_names: List[str]
    nlev_in: List[int]
    layer_cols: List[List[int]]   # per layer: packed column of each input of that layer's IceRow
    ncols: int

    def __init__(self, layer_rows: List[IceRow], names: List[str], nlev: List[int]):
        super().__init__()
        self.layers = nn.ModuleList(layer_rows)
        self.input_names = list(names)
        self.output_names = [layer_rows[0].output_names[0]]
        self.nlev_in = list(nlev)
        off = [0]
        for n_ in nlev:
            off.append(off[-1] + n_)
        self.ncols = off[-1]
        self.layer_cols = [[off[names.index(n_)] + lv
                            for n_, lv in zip(r.input_names, r.input_levels)]
                           for r in layer_rows]

    def _full(self, inputs: torch.Tensor, mask_var: torch.Tensor) -> torch.Tensor:
        nl = len(self.layer_cols)
        out = torch.zeros(inputs.shape[0], nl, self.ncols, dtype=torch.float32)
        for k, row in enumerate(self.layers):
            cols = torch.tensor(self.layer_cols[k], dtype=torch.long)
            jk = row.jac_physical(inputs.index_select(1, cols), mask_var)[:, 0, :]
            out[:, k, :] = out[:, k, :].index_add(1, cols, jk)
        return out

    @torch.jit.export
    def jac_physical(self, inputs: torch.Tensor, mask_var: torch.Tensor,
                     requested_row_indices: torch.Tensor,
                     requested_col_indices: torch.Tensor) -> torch.Tensor:
        full = self._full(inputs, mask_var)
        rows = full.index_select(1, requested_row_indices)
        gather_cols = requested_col_indices.view(1, -1, 1).expand(full.shape[0], -1, 1)
        jac = rows.gather(2, gather_cols).squeeze(2)
        return torch.where(torch.isfinite(jac), jac, torch.zeros_like(jac))

    def forward(self, inputs: torch.Tensor, mask_var: torch.Tensor) -> torch.Tensor:
        return self._full(inputs, mask_var)


def _entries(blocks):
    """Chain emulators as (block index, emulator, output key, wrt keys, input keys)."""
    out = []
    for ib, b in enumerate(blocks):
        for e in b.emulators:
            lv = dict(e.inputs)
            ins = [(nm_, l) for nm_, l in e.inputs]
            out.append((ib, e, (e.output[0], e.output[1]), [(w, lv[w]) for w in e.wrt], ins))
    return out


def layout_single(p, ocean=True):
    """The rows of K for the chain of blocks.layout(p): a list of (output key, cone entries,
    wrt keys, input keys, block_end), in chain order of first appearance of the output."""
    blocks = bl.build_modules(bl.layout(p, ocean=ocean), p)
    ents = _entries(blocks)
    rows = []
    outs = []
    for _, _, o, _, _ in ents:
        if o not in outs:
            outs.append(o)
    for o in outs:
        # backward cone: which emulators can reach o, walking the chain in reverse
        need = {o}
        cone = []
        for ent in reversed(ents):
            ib, e, eo, wrt, ins = ent
            if eo in need:
                cone.append(ent)
                need.update(wrt)
        cone = cone[::-1]
        # structural wrt list: u is kept if o depends on u through at least one emulator
        wrt_keys = []
        for u in need:
            dep, touched = {u}, set()
            for ib in sorted({c[0] for c in cone}):
                new = {c[2] for c in cone if c[0] == ib and any(w in dep for w in c[3])}
                dep |= new
                touched |= new
            if o in touched:
                wrt_keys.append(u)
        # SABER: one level per input name. Keep the order: output's own vars first
        inputs = []
        for c in cone:
            for k in c[4]:
                if k not in inputs:
                    inputs.append(k)
        for k in wrt_keys:
            if k not in inputs:
                inputs.append(k)
        bend, last = [], None
        for i, c in enumerate(cone):
            if last is not None and c[0] != last:
                bend.append(i)
            last = c[0]
        bend.append(len(cone))
        rows.append(dict(output=o, cone=cone, wrt=[k for k in inputs if k in wrt_keys],
                         inputs=inputs, block_end=bend))
    return rows, blocks


def build_rows(p, ocean=True):
    rows, blocks = layout_single(p, ocean=ocean)
    for r in rows:
        keys = []
        for c in r["cone"]:
            for k in [c[2]] + c[3] + c[4]:
                if k not in keys:
                    keys.append(k)
        meta = [dict(inputs=c[4], output=c[2], wrt=c[3]) for c in r["cone"]]
        r["module"] = IceRow([c[1].module for c in r["cone"]], meta, keys, r["output"],
                             r["inputs"], r["block_end"])
    return rows


def group_columns(rows, p):
    """Replace the layer rows q_n(k) by one IceColumn per category (vertical emulator). Returns
    (surface rows, column rows); a column row has keys output, wrt (names), names, nlev, module."""
    nilyr = p["nilyr"]
    from . import names as nm_
    qnames = [nm_.q(n) for n in range(1, p["ncat"] + 1)]
    multi = set(qnames) | {nm_.s(n) for n in range(1, p["ncat"] + 1)}
    surf = [r for r in rows if r["output"][0] not in qnames]
    cols = []
    for qn in qnames:
        layer = sorted([r for r in rows if r["output"][0] == qn], key=lambda r: r["output"][1])
        if not layer:
            continue
        assert [r["output"][1] for r in layer] == list(range(nilyr))
        names = []
        for r in layer:
            for n_, _ in r["inputs"]:
                if n_ not in names:
                    names.append(n_)
        nlev = [nilyr if n_ in multi else 1 for n_ in names]
        wrt = []
        for r in layer:
            for n_, _ in r["wrt"]:
                if n_ not in wrt:
                    wrt.append(n_)
        mod = IceColumn([r["module"] for r in layer], names, nlev)
        cols.append(dict(output=(qn, 0), wrt=wrt, names=names, nlev=nlev, module=mod,
                         layers=layer))
    return surf, cols


def tag(out):
    name, lvl = out
    return f"{name}_l{lvl + 1}" if lvl else name


def write_fragment(rows, path, columns=()):
    """The surface and vertical emulators of the ice part of the one TorchBalance block, and its
    active variables."""
    import os
    import yaml
    active = []
    for r in rows:
        for v in [r["output"][0]] + [k[0] for k in r["wrt"]]:
            if v not in active:
                active.append(v)
    for c in columns:
        for v in [c["output"][0]] + list(c["wrt"]):
            if v not in active:
                active.append(v)
    frag = {"active variables": active,
            "surface emulators": [{"name": r["output"][0], "path": os.path.abspath(r["path"]),
                                   "jacobian wrt": [k[0] for k in r["wrt"]]} for r in rows],
            "vertical emulators": [{"name": c["output"][0], "path": os.path.abspath(c["path"]),
                                    "jacobian wrt": list(c["wrt"])} for c in columns]}
    with open(path, "w") as f:
        f.write("# Ice and ice-ocean rows of K (one TorchBalance instance, one emulator per row).\n")
        yaml.safe_dump(frag, f, sort_keys=False, width=100)
    return frag
