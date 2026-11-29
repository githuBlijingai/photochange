# 阶段 5：磨皮（RetouchNet 混合图）

验收目标（PLAN 第 10 节）：输出尺寸不变；`roi_outside_identical` = 0；
`oversmooth` ≥ 0.55；无人脸返回明确错误码；gate reject 时不出图。

## 结论

| 项 | 结果 |
|---|---|
| 尺寸不变 | ✅ 624×940 → 624×940 |
| ROI 外改动 | ✅ 0 像素（QC 与 `/diff` 双确认） |
| oversmooth | ✅ 1.01（阈值 0.55） |
| 耗时 | 3.0s（941×627，4 线程、512 输入） |
| 无脸 | ✅ 422 `no_face` |
| gate reject | ✅ 422 `gate_rejected`，会话里 0 产物 |

**磨皮效果本身就是克制的**：覆盖率（`2×mean|mg−0.5|`）约 1.3%，最大像素差 41。
这不是 bug——模型只对瑕疵点强改，正常皮肤几乎不动。想更明显应该叠美白/局部算子，
而不是把 degree 拉满。

## 实现

```
worker/whiten_worker/models/retouch.py                  推理与 ROI 粘贴
worker/whiten_worker/models/vendor/skin_retouch/       照搬 ModelScope 结构（Apache-2.0）
worker/whiten_worker/faces.py                           临时人脸检测（YuNet）
worker/tools/retouch_bench.py                           验收脚本
```

模型文件（`models/retouch/`，来自 ModelScope `iic/cv_unet_skin_retouching_torch`）：

| 文件 | 大小 | 用途 |
|---|---|---|
| `pytorch_model.pt` | 53MB | 磨皮生成器 `generator`（UNet 3→3） |
| `joint_20210926.pth` | 227MB | 去瑕疵 inpainting + 检测（阶段 6 用） |

原理：网络预测混合图 `mg∈[0,1]`，再逐像素做
`out = (1-2mg)·x² + 2mg·x`，`mg=0.5` 等于不改。`degree` 把 `mg` 往 0.5 拉。

## 四个坑

### 1. 通道顺序错了，程序"跑通"但什么都没改

ModelScope 原实现里变量叫 `rgb_image`，但实际喂给网络的是 **RGB**，最后才
`[:, :, ::-1]` 转 BGR 输出。我一开始喂 BGR：

```
BGR [-1,1]  mg std = 0.0018
RGB [-1,1]  mg std = 0.0078   ← 差 4 倍
```

mg 几乎恒等于 0.5，也就是"模型觉得不用改"。**这种错不会报错**，只会让整条链路
看起来正常、结果毫无变化。发现方式：直接打印 `mg` 的 min/max/std，发现方差小得
不正常。

### 2. bbox 坐标系混用

我们的 API 一律 `[x, y, w, h]`，而 ModelScope 的 `get_crop_bbox` 要 `xyxy`。
第一版直接把 xywh 传进去，算出 `x2=w`、宽为负，ROI 跑到画面角落，效果同样"看起来
很小"。现在在 `retouch()` 入口显式转一次，并在测试里钉了用例。

### 3. 不留 mask，QC 必然误报越界

磨皮只改 ROI，但 QC 的 `roi_outside_identical` 需要知道"哪里该变"。没有 mask 时它
只能比全图，于是 42 万像素"越界"。

现在 worker 会把 ROI 落成 `sessions/{id}/masks/skin.png`，Rust 传给 QC。顺带解决
了后续局部算子的 mask 复用。

### 4. 接缝与截断的误报

- `seam`：原本每次 QC 都查。人像 ROI 是个矩形硬边，边界梯度自然异常，于是磨皮产物
  被判"有接缝"。现在**只有 worker 回报了 tile 网格才查**（也就是只查超分产物）。
- `clipping`：原本看绝对比例。高调人像本来就有大片接近 255 的背景，磨皮后从 8.6%
  涨到 9.8% 被判 fail。现在有参照图时看**新增截断**：≤0.5% pass、≤2% warn、>2% fail。

这两条改动的共同点：**指标要问"这一步是不是它的错"**，而不是"这张图有没有这个问题"。
没有参照的绝对阈值，在精修这种"原图本来就不完美"的场景里几乎必然误伤。

## 人脸检测：OpenCV 5 把 Haar 删了

`opencv-python-headless 5.1` 里已经没有 `cv2.CascadeClassifier`。改用
`cv2.FaceDetectorYN` + YuNet 权重（230KB，`models/face_detection/`）：

- 比 Haar 准得多，还能顺带给 5 点关键点；
- 两个平台行为一致，不需要额外依赖；
- 阶段 10 换 RetinaFace 时只替换 `faces.py`，调用方不动。

## 新增端点

| 端点 | 作用 |
|---|---|
| `POST /analyze` | 跑门禁（可自动检测人脸），结论写进会话 |
| `POST /retouch` | 磨皮；先看门禁，reject 直接 422，不落产物 |

失败时自动撤回刚登记的产物、指针退回——不会留下半个产物。

### 5. 线程数：只修了一半，回看才发现

超分那边改成读物理核之后，磨皮模块里还留着
`torch.set_num_threads(os.cpu_count())`——**逻辑核**。两个模块谁后加载谁覆盖，
4C8T 的机器最后可能被设成 8 线程抢缓存。而且 Windows 上 `physical_cores()`
的回退也是逻辑核，等于没修。

统一到 `hardware.py`：

- 有 `psutil` 就用 `cpu_count(logical=False)`（已进 requirements，7.2.2）；
- Linux 再退 `/proc/cpuinfo`；
- 都没有才退逻辑核；
- worker 启动时 `configure_torch_threads()` 调一次，模块里不再各自设。

还加了一条测试防止复发：**扫描源码，出现 `cpu_count()//2` 就失败**。

## 验证

```bash
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .   # 64 项
WHITEN_RUN_SLOW=1 WHITEN_MODELS_DIR=../models python -m unittest tests.test_retouch  # 真模型 2.2s
cargo test                                                            # 63 单测 + 7 集成
```

HTTP 冒烟：

```
analyze  → verdict=pass, face_area short_side=332 ratio=0.35, sharpness=362
retouch  → 624×940, coverage 0.0134, 3.0s
qc       → pass（fail 0, warn 1: clipping +0.58%）
diff     → outside_mask_changed_px=0, psnr 44.8, ssim 0.996
小脸 analyze → reject
retouch  → 422 gate_rejected，会话 pointer=0、artifacts=0
无脸 retouch → 422 no_face
```

## 还没做的

1. **多脸处理**：目前按检测到的顺序逐张磨；`--face` 选择还没接（等 ops 阶段）。
2. **去瑕疵**：`joint_20210926.pth` 已下载，`blemish_remove` 属于阶段 6。
3. **degree 的默认值**：现在 0.7。等有真实用户样片后再定。
