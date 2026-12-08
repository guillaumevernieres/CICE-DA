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
