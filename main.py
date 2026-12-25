# SYD-MOTR - Inference entry point
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Run SYD-MOTR on a validation or test split."""

import argparse
from pathlib import Path

from script.inference import inference_offline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-C", "--config", type=Path, required=True, help="Benchmark YAML file")
    parser.add_argument("-M", "--split", choices=("val", "test"), default="test")
    parser.add_argument("--data-root", type=Path, default=Path("datasets"), help="Parent of the dataset folders")
    parser.add_argument("--checkpoint", type=Path, help="Override the default checkpoint path")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("-V", "--sequences", nargs="+", help="Sequence names for a subset run")
    parser.add_argument("--output", type=Path, help="New run directory. Defaults to outputs/<dataset>/<split>")
    parser.add_argument("--check-only", action="store_true", help="Load the checkpoint into the model on CPU, then exit")
    inference_offline(parser.parse_args())


if __name__ == "__main__":
    main()
