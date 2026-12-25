# Modified for the SYD-MOTR forward benchmark.
# Copyright (c) Ruopeng Gao. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from MOTR (https://github.com/megvii-research/MOTR)
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------
from math import floor


def get_new_hw(current_wh, new_short_size, new_long_max_size) -> tuple[int, int]:
    w, h = current_wh
    if new_long_max_size is not None:
        min_wh, max_wh = float(min(w, h)), float(max(w, h))
        if max_wh / min_wh * new_short_size > new_long_max_size:
            new_short_size = int(floor(new_long_max_size * min_wh / max_wh))

    if w < h:
        new_w = new_short_size
        new_h = int(round(new_short_size * h / w))
    else:
        new_h = new_short_size
        new_w = int(round(new_short_size) * w / h)
    return new_h, new_w
