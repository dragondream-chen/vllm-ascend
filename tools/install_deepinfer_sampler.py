# SPDX-License-Identifier: Apache-2.0
"""Install the unmodified Ascend sampling kernels from DeepInfer 70081482."""

import argparse
import hashlib
import shutil
import sysconfig
from pathlib import Path

SOURCES = {
    "common.py": "687771296176af29dfffc0542dda4af4e40be2584a6494a111ff77ffd97dcdc7",
    "asc/fused_sample.py": "29777565659d745f7e7eeeca0c5a1519aa64d72f6d9fa35e6f16d45e3739ff15",
    "asc/random_sampling.py": "6eba636157ca4606b707cc13e2923ae57a729669c37d49d5883bf6b1e0f65e6c",
    "asc/sampler.py": "fa1578ad3c444bd9977390dae404a47b8587732d4795fe4e538c3303fd9ba737",
}


def install(checkout, target):
    source = checkout / "deepinfer/model_executor/layers/tilelang_ops"
    for name, digest in SOURCES.items():
        if hashlib.sha256((source / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"Unexpected DeepInfer kernel revision: {name}")
    package = target / "deepinfer_asc_sampler"
    (package / "asc").mkdir(exist_ok=True, parents=True)
    for name in SOURCES:
        shutil.copyfile(source / name, package / name)
    for directory in (package, package / "asc"):
        (directory / "__init__.py").touch()
    shutil.copyfile(checkout / "LICENSE", package / "LICENSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--target", type=Path, default=Path(sysconfig.get_path("purelib")))
    args = parser.parse_args()
    install(args.checkout, args.target)
