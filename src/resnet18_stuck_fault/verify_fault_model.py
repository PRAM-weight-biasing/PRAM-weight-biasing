# -*- coding: utf-8 -*-
"""Checks of FaultNoiseModel (PLAN.md, stage 1). CPU only, no test-set inference.

    cd src && python -m resnet18_stuck_fault.verify_fault_model

 1. f = 0 is bit-identical to TestNoiseModel (programming + drift, global random state included)
 2. f > 0: pairs without a stuck cell are bit-identical to f = 0, and the global random state is untouched
 3. programmed weight of the pairs with a stuck cell = direct calculation; fraction of stuck cells = f
 4. fault sets are nested in f and identical for every mapping
 5. through the aihwkit tiles (analog ResNet-18): f = 0 gives the weights of the unmodified pipeline at every time,
    and the weight error right after programming agrees with weight_error_fault.py
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU: inference runs may be using it

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from densenet121.inference_dn import DenseNetInference  # noqa: E402
from module.g_converter import MappedConductanceConverter  # noqa: E402
from module.inference import InferenceCondition  # noqa: E402
from module.noise_pcm import TestNoiseModel  # noqa: E402
from resnet18_prog_noise.run_inference import MAPPINGS, MODELS, load_models  # noqa: E402
from resnet18_stuck_fault.noise_fault import FaultNoiseModel, new_token  # noqa: E402
from resnet18_stuck_fault.run_inference import FaultInference, fault_fractions  # noqa: E402

TIMES = [1, 24 * 3600, 30 * 24 * 3600, 12 * 30 * 24 * 3600]
FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def base_model(mapping, noise):
    method, distortion = MAPPINGS[mapping]
    conv = None if method == "naive" else MappedConductanceConverter(g_max=25, g_min=0.1, distortion_f=distortion,
                                                                     profile="1month")
    return TestNoiseModel(g_max=25, g_min=0.1, prog_noise_scale=noise[0], read_noise_scale=noise[1],
                          drift_noise_scale=noise[2], g_converter=conv)


def run(nm, w, seed=7):
    """Programming, then drift to each time, seeded as InferenceModel.HWinference does. Returns weights + rng probes."""
    torch.manual_seed(seed)
    w_prog, prm = nm.apply_programming_noise(w)
    out, probes = [w_prog], [torch.rand(1).item()]
    for t in TIMES:
        torch.manual_seed(seed)
        out.append(nm.apply_drift_noise(w_prog, prm, t))
        probes.append(torch.rand(1).item())
    return out, probes, prm


def noise_model_level():
    torch.manual_seed(0)
    w = torch.randn(64, 576) * 0.05
    w[0, 0] = 0.6                                  # a layer maximum well above the bulk, as in the real layers
    for mapping in ("naive", "pDCM33", "pDCM66", "DCM"):
        print(f"\n{mapping}")
        for noise in ([1, 1, 1], [0, 0, 0]):
            base = base_model(mapping, noise)
            ref, ref_probe, _ = run(base, w)
            f0, f0_probe, _ = run(FaultNoiseModel.from_noise_model(base, token=new_token()), w)
            check(f"noise {noise}: f = 0 identical to TestNoiseModel",
                  all(torch.equal(a, b) for a, b in zip(ref, f0)) and ref_probe == f0_probe)
            for kind, pct in (("low", 3.0), ("high", 0.3), ("mix", 1.0)):
                f_low, f_high = fault_fractions(kind, pct)
                nm = FaultNoiseModel.from_noise_model(base, f_low=f_low, f_high=f_high, fault_seed=42, token=new_token())
                out, probe, prm = run(nm, w)
                idx = prm[3]
                healthy = torch.ones(w.numel(), dtype=torch.bool)
                healthy[idx] = False
                same = all(torch.equal(a.flatten()[healthy], b.flatten()[healthy]) for a, b in zip(ref, out))
                moved = all((a.flatten()[idx] != b.flatten()[idx]).float().mean() > 0.5 for a, b in zip(ref, out))
                check(f"noise {noise}, {kind} {pct:g} %: healthy pairs identical, random state untouched, faulty pairs differ",
                      same and probe == ref_probe and moved, f"({idx.numel()} faulty pairs of {w.numel()})")
                if noise == [0, 0, 0]:
                    (lo_p, hi_p), (lo_m, hi_m) = nm.fault_masks(w.shape, 0)
                    (gp, gm), cp = nm.g_converter.convert_to_conductances(w)
                    gp = torch.where(hi_p, torch.tensor(25.0), torch.where(lo_p, torch.tensor(0.1), gp))
                    gm = torch.where(hi_m, torch.tensor(25.0), torch.where(lo_m, torch.tensor(0.1), gm))
                    direct = nm.g_converter.convert_back_to_weights([gp, gm], cp)
                    frac_low = (lo_p.float().mean() + lo_m.float().mean()).item() / 2
                    frac_high = (hi_p.float().mean() + hi_m.float().mean()).item() / 2
                    check(f"{kind} {pct:g} %: programmed weights = direct calculation",
                          torch.allclose(out[0], direct, atol=1e-6),
                          f"stuck cells: low {frac_low * 100:.2f} %, high {frac_high * 100:.2f} %")

    # nested in f, independent of the mapping
    a = FaultNoiseModel.from_noise_model(base_model("naive", [0, 0, 0]), f_high=0.003, fault_seed=42)
    b = FaultNoiseModel.from_noise_model(base_model("DCM", [0, 0, 0]), f_high=0.03, fault_seed=42)
    c = FaultNoiseModel.from_noise_model(base_model("DCM", [0, 0, 0]), f_low=0.03, fault_seed=42)
    d = FaultNoiseModel.from_noise_model(base_model("DCM", [0, 0, 0]), f_low=0.03, fault_seed=43)
    ma, mb, mc, md = (m.fault_masks(w.shape, 3) for m in (a, b, c, d))
    print()
    check("fault set at 0.3 % is inside the set at 3 % (other mapping, same seed)",
          all(bool((ma[i][1] & ~mb[i][1]).sum() == 0) for i in range(2)))
    check("SA-low and SA-high use the same positions at the same f", all(torch.equal(mb[i][1], mc[i][0]) for i in range(2)))
    check("another seed gives other positions", not torch.equal(mc[0][0], md[0][0]))
    check("another tile gives other positions", not torch.equal(mc[0][0], c.fault_masks(w.shape, 4)[0][0]))


def stuck_pair_trajectory():
    """One weight = 0 whose G- cell is stuck: weight (in units of the layer maximum) after drift compensation."""
    print("\nw = 0, G- stuck, no noise: weight / w_max after compensation with the fixed alpha (DCM family)"
          " and uncompensated (naive: GDC is set by the whole tile, not shown)")
    w = torch.tensor([[1.0, 0.0]])
    rows = []
    for mapping in ("naive", "pDCM33", "pDCM66", "DCM"):
        for kind in ("low", "high"):
            nm = FaultNoiseModel.from_noise_model(base_model(mapping, [0, 0, 0]))
            (gp, gm), cp = nm.g_converter.convert_to_conductances(w)
            g_stuck = torch.tensor(25.0 if kind == "high" else 0.1)
            cells = [gp[0, 1:], g_stuck.reshape(1)]
            nus = [nm.generate_drift_coefficients(c) for c in cells]
            row = {"mapping": mapping, "G- stuck": kind, "G+ (uS)": round(cells[0].item(), 2)}
            for t, label in zip([0] + TIMES, ["t = 0", "1 s", "1 day", "1 month", "1 year"]):
                g_t = [nm.apply_drift_noise_to_conductance(c, nu, t) for c, nu in zip(cells, nus)]
                value = nm.g_converter.convert_back_to_weights(g_t, cp).item()
                alpha = 1.0 if mapping == "naive" else (1 + t / 20) ** 0.024282
                row[label] = round(value * alpha, 3)
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


def tile_level():
    print("\nthrough the aihwkit tiles (Original ResNet-18, CPU)")
    os.chdir(SRC_DIR)
    model_dict = load_models(["original"])
    name = MODELS["original"][0]
    reference = {n: p.detach().clone() for n, p in model_dict[name].named_parameters() if p.dim() > 1}
    den = sum(p.pow(2).sum().item() for p in reference.values())
    precalc = pd.read_csv(os.path.join(HERE, "results", "precalc_weight_error.csv"))
    precalc = precalc[precalc.model == "original"]

    def tile_weights(runner, noise, t_list, seed=42):
        runner.model, runner.model_name = model_dict[name], name
        cond = InferenceCondition(gdc=True, ideal_io=True, noise=noise, g_list=[0.1, 25], io_res_bits=[7, 9],
                                  io_noise=[0.0, 0.0])
        if isinstance(runner, FaultInference):
            runner._fault_seed, runner._token = seed, new_token()
        torch.manual_seed(seed)
        analog = runner.ConvertModel(cond)
        analog.eval()
        out = []
        for t in t_list:
            torch.manual_seed(seed)
            analog.drift_analog_weights(t)
            out.append([tile.get_weights()[0].clone() for tile in analog.analog_tiles()])
        return out

    common = dict(model_dict=model_dict, n_rep_hw=1, gdc_list=[True], io_list=[True], g_list=[[0.1, 25]],
                  io_res_list=[[7, 9]], io_noise_list=[[0.0, 0.0]], compensation_alpha="auto")
    for mapping in ("naive", "DCM"):
        method, distortion = MAPPINGS[mapping]
        kw = dict(common, mapping_method=method, distortion_f=distortion)
        noise = [1, 1, 1]
        ref = tile_weights(DenseNetInference(noise_list=[noise], **kw), noise, [1, 30 * 24 * 3600])
        f0 = tile_weights(FaultInference(noise_list=[noise], fault_kind="high", fault_percent=0.0, **kw), noise,
                          [1, 30 * 24 * 3600])
        check(f"{mapping}: f = 0 tile weights identical to the unmodified pipeline (1 s, 1 month, noise {noise})",
              all(torch.equal(a, b) for ta, tb in zip(ref, f0) for a, b in zip(ta, tb)), f"({len(ref[0])} tiles)")

        noise = [0, 0, 0]
        ideal = tile_weights(FaultInference(noise_list=[noise], fault_kind="high", fault_percent=0.0, **kw), noise, [0])
        for kind, pct in (("high", 0.1), ("low", 1.0)):
            w_f = tile_weights(FaultInference(noise_list=[noise], fault_kind=kind, fault_percent=pct, **kw), noise, [0])
            num = sum((a - b).pow(2).sum().item() for a, b in zip(ideal[0], w_f[0]))
            err = (num / den) ** 0.5
            exp = precalc[(precalc.mapping == mapping) & (precalc.fault == f"SA-{kind}")
                          & ((precalc.fault_fraction - pct / 100).abs() < 1e-12)].rel_weight_error.item()
            check(f"{mapping}, SA-{kind} {pct:g} %: weight error in the tiles {err:.3f} vs precalc {exp:.3f}",
                  abs(err / exp - 1) < 0.05)


if __name__ == "__main__":
    noise_model_level()
    stuck_pair_trajectory()
    tile_level()
    print("\n" + ("ALL CHECKS PASSED" if not FAILED else f"FAILED: {FAILED}"))
    sys.exit(1 if FAILED else 0)
