#!/bin/sh
# Adapted for SYD-MOTR inference.
# ------------------------------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see docs/THIRD_PARTY_LICENSES.txt]
# ------------------------------------------------------------------------------------------------
# Modified from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0
# ------------------------------------------------------------------------------------------------

set -eu
cd "$(dirname "$0")"
python setup.py build install
