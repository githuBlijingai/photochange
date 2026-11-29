"""模型源码（vendored from ModelScope，Apache-2.0）。

来源：
  https://github.com/modelscope/modelscope
  modelscope/models/cv/skin_retouching/unet_deploy.py
  modelscope/models/cv/skin_retouching/utils.py

只保留本项目要用的部分，并做了两处改动：
1. 去掉 modelscope / einops / weights_init 依赖（我们只加载 state_dict，不需要初始化策略）；
2. `gen_diffuse_mask` 改成向量化实现（原版 500×500 双循环，Python 里要半秒）。
"""

from .unet import UNet
from .utils import (
    gen_diffuse_mask,
    get_crop_bbox,
    get_roi_without_padding,
    preprocess_roi,
    roi_to_tensor,
    smooth_border_mg,
)

__all__ = [
    "UNet",
    "gen_diffuse_mask",
    "get_crop_bbox",
    "get_roi_without_padding",
    "preprocess_roi",
    "roi_to_tensor",
    "smooth_border_mg",
]
