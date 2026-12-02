# -*- coding: utf-8 -*-
"""Model loader for the DenseNet-121 experiment (counterpart of module/model_loader.py).

A model is addressed by a spec string:
    "vanilla"        pretrained DenseNet-121 (CIFAR-10, 94.06 %)
    "p0.6@0.0001"    DRR model: pruning ratio 0.6, fine-tuning lr 1e-4
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(SRC_DIR)
for path in (SRC_DIR, REPO_DIR):
    if path not in sys.path:
        sys.path.append(path)

from model.PyTorch_CIFAR10.cifar10_models.densenet import densenet121  # noqa: E402


class DenseNetLoader:
    ckpt_dir = os.path.join(HERE, "checkpoints")
    vanilla_name = "vanilla-Densenet121"
    pruning_list = [0.2, 0.4, 0.6, 0.8]
    lr_list = [1e-4, 5e-5, 1e-5]
    epochs = 50

    @staticmethod
    def parse_spec(spec: str):
        """'vanilla' -> None,  'p0.6@1e-4' -> (0.6, 0.0001)"""
        if spec == "vanilla":
            return None
        try:
            pruning, lr = spec.lstrip("p").split("@")
            return float(pruning), float(lr)
        except ValueError:
            raise ValueError(f"Invalid model spec '{spec}'. Use 'vanilla' or 'p<pruning>@<lr>', e.g. 'p0.6@1e-4'.")

    @classmethod
    def all_specs(cls) -> list:
        return ["vanilla"] + [f"p{p}@{lr}" for lr in cls.lr_list for p in cls.pruning_list]

    @classmethod
    def model_name(cls, spec: str) -> str:
        parsed = cls.parse_spec(spec)
        if parsed is None:
            return cls.vanilla_name
        pruning, lr = parsed
        return f"Densenet121_p{pruning}_lr{lr}"

    @classmethod
    def run_folder(cls, spec: str) -> str:
        pruning, lr = cls.parse_spec(spec)
        return os.path.join(cls.ckpt_dir, f"Densenet121_p{pruning}", f"FT_{lr}_{cls.epochs}")

    @classmethod
    def load_models(cls, specs: list) -> dict:
        """Return {model_name: model}. A DRR model is loaded only if its fine-tuning has finished."""
        # done.json is written when a fine-tuning run completes; best_model_param.pth alone may be mid-training
        missing = [
            spec for spec in specs
            if cls.parse_spec(spec) is not None
            and not os.path.exists(os.path.join(cls.run_folder(spec), "done.json"))
        ]
        if missing:
            raise FileNotFoundError(
                "Fine-tuning not finished for: " + ", ".join(missing)
                + f"\n(looked for done.json under {cls.ckpt_dir})"
            )

        model_dict = {}
        for spec in specs:
            name = cls.model_name(spec)
            if cls.parse_spec(spec) is None:
                model = densenet121(pretrained=True)
            else:
                model = densenet121(pretrained=False)
                state_dict = torch.load(
                    os.path.join(cls.run_folder(spec), "best_model_param.pth"), map_location="cpu"
                )
                model.load_state_dict(state_dict)
            model.eval()
            model_dict[name] = model
            print(f" Model loaded : {name}")

        return model_dict
