"""Bound every inferred intermediate tensor in DRTriton PyTorch references."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from collections import Counter
from pathlib import Path

import modal

TRAIN = Path(os.environ["HALO_DRT_CASES"]) if modal.is_local() else Path("/workspace/train")
EVAL = Path(os.environ["HALO_DRT_EVAL"]) if modal.is_local() else Path("/workspace/eval")
TRAIN_SHA = hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest() if modal.is_local() else ""
EVAL_SHA = hashlib.sha256((EVAL / "manifest.json").read_bytes()).hexdigest() if modal.is_local() else ""
MAX_INTERMEDIATE_ELEMENTS = 1_048_576
app = modal.App("halo-drtriton-meta-preflight")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(TRAIN), "/workspace/train")
         .add_local_dir(str(EVAL), "/workspace/eval"))


@app.function(image=image, volumes={"/mnt/checkpoints": volume},
              cpu=4, memory=16000, timeout=1800)
def check(train_sha: str, eval_sha: str, run_tag: str = "v1") -> dict:
    import torch  # noqa: PLC0415
    from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC0415

    class SizeCap(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.max_elements = 0

        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))

            def check_tensor(value):
                if isinstance(value, torch.Tensor):
                    self.max_elements = max(self.max_elements, value.numel())
                    if value.numel() > MAX_INTERMEDIATE_ELEMENTS:
                        raise RuntimeError(f"intermediate exceeds cap: {value.numel()}")
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        check_tensor(item)

            check_tensor(result)
            return result

    if not run_tag.replace("-", "").isalnum():
        raise ValueError(run_tag)
    output = Path("/mnt/checkpoints") / f"drtriton-meta-preflight-{run_tag}"
    output.mkdir(exist_ok=True)
    results = {}
    for label, directory, digest in (("train", TRAIN, train_sha), ("eval", EVAL, eval_sha)):
        manifest_file = directory / "manifest.json"
        if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{label} manifest changed")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        rows = []
        for case in manifest["cases"]:
            path = directory / case["case"] / "reference.py"
            source = path.read_text(encoding="utf-8")
            if hashlib.sha256(source.encode()).hexdigest() != case["reference_sha256"]:
                raise RuntimeError("Reference changed: " + case["case"])
            module = types.ModuleType("reference")
            cap = SizeCap()
            try:
                exec(compile(source, str(path), "exec"), module.__dict__)
                with torch.device("meta"), cap:
                    inputs = module.get_inputs()
                    outputs = module.fused_operator(*inputs)
                tensors = outputs if isinstance(outputs, (tuple, list)) else [outputs]
                sizes = [value.numel() for value in tensors if isinstance(value, torch.Tensor)]
                if not sizes:
                    raise RuntimeError("No tensor outputs")
                row = {"case": case["case"], "status": "bounded",
                       "max_intermediate_elements": cap.max_elements,
                       "output_elements": sizes}
            except Exception as error:
                row = {"case": case["case"], "status": "meta_error",
                       "max_intermediate_elements": cap.max_elements,
                       "error": repr(error)[-500:]}
            rows.append(row)
        (output / f"{label}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8")
        results[label] = {"manifest_sha256": digest, "cases": len(rows),
                          "status": dict(Counter(row["status"] for row in rows)),
                          "bounded_case_ids": [row["case"] for row in rows
                                               if row["status"] == "bounded"]}
    (output / "summary.json").write_text(json.dumps(results, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return results


@app.local_entrypoint()
def main(run_tag: str = "v1") -> None:
    result = check.remote(TRAIN_SHA, EVAL_SHA, run_tag)
    sys.stdout.write("DRT_META_PREFLIGHT " + json.dumps(result, sort_keys=True) + "\n")
