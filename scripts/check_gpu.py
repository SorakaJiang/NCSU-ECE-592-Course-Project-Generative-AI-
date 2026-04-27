"""Check that PyTorch can actually run CUDA kernels on the visible GPU."""
from __future__ import annotations

import sys


def main() -> None:
    import torch

    print(f"torch: {torch.__version__}")
    print(f"torch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"compiled arch list: {torch.cuda.get_arch_list()}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to PyTorch in this environment.")

    device_count = torch.cuda.device_count()
    print(f"visible CUDA devices: {device_count}")
    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        capability = f"sm_{props.major}{props.minor}"
        print(f"GPU {i}: {props.name}, capability={capability}, memory={props.total_memory / 1024**3:.1f} GiB")

    x = torch.ones((1024, 1024), device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print(f"CUDA matmul smoke test OK: {float(y[0, 0].item())}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"GPU check failed: {exc}", file=sys.stderr)
        raise

