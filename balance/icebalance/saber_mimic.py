"""A Python copy of what SABER does with the blocks of blocks.py, to test the exported
TorchScript modules exactly as the C++ uses them:

- TorchBalanceSurfaceEmulator.cc: pack the background inputs at their levels as float32
  [nnodes, ninputs], call jac_physical(inputs, mask = ones [nnodes, 1]), keep the float32
  column of each "jacobian wrt" name (matched to the input of that name) as a double field.
- TorchBalance::multiply / multiplyAD: one pass on a copy of the increment,
  d(out)[out_level] += J * d(in)[in_level], and its transpose.
- OuterBlockChain: the forward multiply applies the blocks in yaml order (first listed first:
  the chain is built from the last-listed, outermost, block inward), the adjoint in reverse.

Fields are dicts name -> torch float64 tensor [nnodes, nlevels].
"""
import torch


class TorchBalanceMimic:
    def __init__(self, blocks, background, use_files=False):
        self.blocks = blocks
        per_block = []  # per block, yaml order: list of (out, out_level, in, in_level, J [nnodes])
        for b in blocks:
            entries = []
            for e in b.emulators:
                mod = torch.jit.load(e.path) if use_files else e.module
                names = list(mod.input_names)
                levels = list(mod.input_levels)
                cols = [background[n][:, lv].to(torch.float32) for n, lv in zip(names, levels)]
                inputs = torch.stack(cols, dim=1)
                mask = torch.ones(inputs.shape[0], 1, dtype=torch.float32)
                jac = mod.jac_physical(inputs, mask)
                assert jac.dtype == torch.float32 and jac.shape == (inputs.shape[0], 1, len(names))
                out, olev = mod.output_names[0], int(mod.output_levels[0])
                for w in e.wrt:
                    i = names.index(w)
                    entries.append((out, olev, w, levels[i], jac[:, 0, i].to(torch.float64)))
            per_block.append(entries)
        # OuterBlockChain.cc: "for (int jb = params.size()-1; jb >= 0; --jb) ... push_back", so
        # outer_[0] is the last-listed (outermost) block
        self.outer = per_block[::-1]

    @staticmethod
    def _copy(dx):
        return {k: v.clone() for k, v in dx.items()}

    def multiply(self, dx):
        # applyOuterBlocks: for (it = outerBlocks_.rbegin(); ...) multiply
        dx = self._copy(dx)
        for entries in reversed(self.outer):
            src = self._copy(dx)
            for out, ol, inp, il, J in entries:
                dx[out][:, ol] += J * src[inp][:, il]
        return dx

    def multiply_ad(self, dy):
        # applyOuterBlocksAD: for (it = outerBlocks_.begin(); ...) multiplyAD
        dy = self._copy(dy)
        for entries in self.outer:
            src = self._copy(dy)
            for out, ol, inp, il, J in entries:
                dy[inp][:, il] += J * src[out][:, ol]
        return dy

    def subset(self, idx):
        """The same operator on a subset of the nodes (idx: LongTensor)."""
        m = TorchBalanceMimic.__new__(TorchBalanceMimic)
        m.blocks = self.blocks
        m.outer = [[(o, ol, i, il, J[idx]) for o, ol, i, il, J in entries]
                   for entries in self.outer]
        return m


class SingleBlockMimic:
    """One TorchBalance instance holding every row of K (single.py): one pass on a copy of the
    unbalanced increment, d(out)[out_level] += J * d(in)[in_level], and its transpose."""

    def __init__(self, rows, background, use_files=False, columns=()):
        self.entries = []
        for c in columns:
            # TorchBalanceVerticalEmulator.cc: pack all levels of each input, request
            # (row, col) pairs: one-level input -> every output level (broadcast), else diagonal
            mod = torch.jit.load(c["path"]) if use_files else c["module"]
            names, nlev = list(mod.input_names), list(c["nlev"])
            inputs = torch.cat([background[n][:, :L].to(torch.float32)
                                for n, L in zip(names, nlev)], dim=1)
            off = [0]
            for L in nlev:
                off.append(off[-1] + L)
            out = mod.output_names[0]
            nout = background[out].shape[1]
            mask = torch.ones(inputs.shape[0], 1, dtype=torch.float32)
            for w in c["wrt"]:
                i = names.index(w)
                nin = nlev[i]
                nst = nout if nin == 1 else min(nout, nin)
                rws = torch.arange(nst, dtype=torch.long)
                cls = torch.tensor([off[i] + (0 if nin == 1 else k) for k in range(nst)],
                                   dtype=torch.long)
                jac = mod.jac_physical(inputs, mask, rws, cls)
                for k in range(nst):
                    self.entries.append((out, k, w, 0 if nin == 1 else k,
                                         jac[:, k].to(torch.float64)))
        for r in rows:
            mod = torch.jit.load(r["path"]) if use_files else r["module"]
            names = list(mod.input_names)
            levels = list(mod.input_levels)
            cols = [background[n][:, lv].to(torch.float32) for n, lv in zip(names, levels)]
            inputs = torch.stack(cols, dim=1)
            mask = torch.ones(inputs.shape[0], 1, dtype=torch.float32)
            jac = mod.jac_physical(inputs, mask)
            assert jac.dtype == torch.float32 and jac.shape == (inputs.shape[0], 1, len(names))
            out, olev = mod.output_names[0], int(mod.output_levels[0])
            for w, _ in r["wrt"]:
                i = names.index(w)
                self.entries.append((out, olev, w, levels[i], jac[:, 0, i].to(torch.float64)))

    def multiply(self, dx):
        src = {k: v.clone() for k, v in dx.items()}
        dx = {k: v.clone() for k, v in dx.items()}
        for out, ol, inp, il, J in self.entries:
            dx[out][:, ol] += J * src[inp][:, il]
        return dx

    def multiply_ad(self, dy):
        src = {k: v.clone() for k, v in dy.items()}
        dy = {k: v.clone() for k, v in dy.items()}
        for out, ol, inp, il, J in self.entries:
            dy[inp][:, il] += J * src[out][:, ol]
        return dy
