# -*- coding: utf-8 -*-
"""PCM noise model with stuck-at faults (PLAN.md, section 2).

FaultNoiseModel is module.noise_pcm.TestNoiseModel plus a random set of stuck cells:

  stuck-at-low  : G = g_min (0.1 uS)
  stuck-at-high : G = g_max (25 uS)

Each cell (G+ and G- separately) gets one uniform random number u from a private generator that depends only on
(fault_seed, tile index):

  low  : u < f_low
  high : f_low <= u < f_low + f_high

so the fault positions are random, identical for every mapping / model with the same weight shapes, and nested
in f. A stuck cell gets no programming noise; it drifts and gets read noise like any other cell at that conductance.

Why the pairs with a stuck cell are handled separately
------------------------------------------------------
The aihwkit inference tile keeps only the programmed *weights* and converts them back to conductances every time
drift is applied, so per-cell state is lost. Here the pairs that contain a stuck cell keep their two conductances and
drift coefficients (packed into the drift-noise-parameter list the tile passes back) and are drifted cell by cell.
All other pairs go through exactly the computation of TestNoiseModel, with the same random draws:
with f = 0 the result is bit-identical to TestNoiseModel, and for f > 0 the healthy pairs are bit-identical to f = 0.
"""
from contextlib import contextmanager
from copy import deepcopy
from typing import List, Tuple

import torch
from torch import Tensor
from torch.autograd import no_grad

from module.noise_pcm import TestNoiseModel

# number of tiles programmed so far, per model instance (token). Lives outside the noise model because every tile
# holds its own copy of the rpu_config.
_TILE_COUNT = {}
_NEXT_TOKEN = [0]


def new_token() -> int:
    """One token per analog model (i.e. per repetition): tiles are numbered in the order they are programmed."""
    _NEXT_TOKEN[0] += 1
    return _NEXT_TOKEN[0]


@contextmanager
def _private_rng(seed: int):
    """Run a block with its own seed and leave the global CPU / CUDA random state untouched."""
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


class FaultNoiseModel(TestNoiseModel):

    @classmethod
    def from_noise_model(cls, base: TestNoiseModel, f_low: float = 0.0, f_high: float = 0.0, fault_seed: int = 0,
                         token: int = 0) -> "FaultNoiseModel":
        """Same parameters and converter as `base` (so nothing of the simulation is redefined here) + faults."""
        if f_low < 0 or f_high < 0 or f_low + f_high > 1:
            raise ValueError(f"invalid fault fractions: low {f_low}, high {f_high}")
        new = cls.__new__(cls)
        new.__dict__.update(deepcopy(base.__dict__))
        new.f_low = float(f_low)
        new.f_high = float(f_high)
        new.fault_seed = int(fault_seed)
        new.fault_token = int(token)
        return new

    # ------------------------------------------------------------------
    def fault_masks(self, shape, tile_idx: int) -> List[Tuple[Tensor, Tensor]]:
        """[(low, high) for G+, (low, high) for G-]: boolean masks on the CPU."""
        gen = torch.Generator().manual_seed(self._seed(tile_idx))
        masks = []
        for _ in range(2):
            u = torch.rand(shape, generator=gen)
            masks.append((u < self.f_low, (u >= self.f_low) & (u < self.f_low + self.f_high)))
        return masks

    def _seed(self, tile_idx: int, stream: int = 0) -> int:
        return (self.fault_seed * 1_000_003 + tile_idx * 7_919 + stream * 104_729 + 12_345) % (2 ** 62)

    # ------------------------------------------------------------------
    @no_grad()
    def apply_programming_noise(self, weights: Tensor) -> Tuple[Tensor, List[Tensor]]:
        tile_idx = _TILE_COUNT.get(self.fault_token, 0)
        _TILE_COUNT[self.fault_token] = tile_idx + 1

        # --- TestNoiseModel (BaseNoiseModel.apply_programming_noise), unchanged, same random draws
        target, params = self.g_converter.convert_to_conductances(weights)
        if len(target) != 2:
            raise ValueError("FaultNoiseModel needs a converter with one device pair per weight")
        g_prog, nu = [], []
        for g_target in target:
            g_prog.append(self.apply_programming_noise_to_conductance(g_target))
            nu.append(self.generate_drift_coefficients(g_target))
        w_clean = self.g_converter.convert_back_to_weights(g_prog, params)

        scale = torch.as_tensor(params["scale_ratio"], dtype=weights.dtype, device=weights.device).reshape(1)
        empty = torch.zeros(0, dtype=weights.dtype, device=weights.device)
        no_fault = [nu[0], nu[1], w_clean, torch.zeros(0, dtype=torch.long, device=weights.device),
                    empty, empty, empty, empty, scale, torch.tensor([tile_idx])]
        if self.f_low + self.f_high == 0:
            return w_clean, no_fault

        # --- stuck cells
        masks = [(lo.to(weights.device), hi.to(weights.device)) for lo, hi in self.fault_masks(weights.shape, tile_idx)]
        pair = (masks[0][0] | masks[0][1] | masks[1][0] | masks[1][1]).flatten()
        idx = pair.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return w_clean, no_fault

        g_f, nu_f = [], []
        with _private_rng(self._seed(tile_idx, stream=1)):
            for g, nu_cell, (lo, hi) in zip(g_prog, nu, masks):
                stuck = lo | hi
                g_stuck = torch.where(hi, torch.full_like(g, self.g_max), torch.full_like(g, self.g_min))
                g_cell = torch.where(stuck, g_stuck, g)
                # drift coefficient of a stuck cell: the device model evaluated at the stuck conductance
                nu_cell = torch.where(stuck, self.generate_drift_coefficients(g_stuck), nu_cell)
                g_f.append(g_cell.flatten()[idx].clone())
                nu_f.append(nu_cell.flatten()[idx].clone())

        w_prog = w_clean.clone()
        w_prog.view(-1)[idx] = self.g_converter.convert_back_to_weights(g_f, params)
        return w_prog, [nu[0], nu[1], w_clean, idx, g_f[0], g_f[1], nu_f[0], nu_f[1], scale, torch.tensor([tile_idx])]

    @no_grad()
    def apply_drift_noise(self, weights: Tensor, drift_noise_parameters: List[Tensor], t_inference: float) -> Tensor:
        nu_p, nu_m, w_clean, idx, gp_f, gm_f, nup_f, num_f, scale, tile_idx = drift_noise_parameters

        # --- TestNoiseModel (BaseNoiseModel.apply_drift_noise) on the fault-free programmed weights, unchanged
        target, params = self.g_converter.convert_to_conductances(w_clean)
        noisy = [self.apply_drift_noise_to_conductance(g, nu, t_inference) for g, nu in zip(target, (nu_p, nu_m))]
        w = self.g_converter.convert_back_to_weights(noisy, params)
        if idx.numel() == 0:
            return w

        # --- pairs with a stuck cell: each cell drifts from its own conductance
        with _private_rng(self._seed(int(tile_idx), stream=2)):
            g_t = [self.apply_drift_noise_to_conductance(gp_f, nup_f, t_inference),
                   self.apply_drift_noise_to_conductance(gm_f, num_f, t_inference)]
        w = w.clone()
        # the cells were programmed with the scale of the target weights
        w.view(-1)[idx] = self.g_converter.convert_back_to_weights(g_t, {"scale_ratio": scale})
        return w
