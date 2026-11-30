"""GPEN 生成器（vendor，纯 PyTorch）。

来源：
- 网络结构：ModelScope `models/cv/image_portrait_enhancement/gpen.py`
  （Apache-2.0），与作者开源版 `yangxy/GPEN` 的 `face_model/gpen_model.py` 一致；
- 底层算子：stylegan2-pytorch 的 `fused_act` / `upfirdn2d`（MIT），见 `ops.py`。

只保留推理需要的部分，不引 basicsr / facexlib，也不编译 CUDA 扩展。
"""

from .gpen import FullGenerator, Generator

__all__ = ["FullGenerator", "Generator"]
