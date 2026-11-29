# 阶段 6：美白 + 影调/色彩算子

纯 numpy + cv2，不引入任何新模型。本阶段把"改图"从两个模型端点（超分、磨皮）
扩展成一套可组合的确定性算子，并且把**参数单位**一次性定死，避免 agent 在
EV / 开尔文 / 百分比之间猜。

## 1. 先定参数（与用户逐项确认）

计划里没写死的六项，在动手前用一张问题卡确认，六项全部按推荐值实现：

| # | 参数 | 决定 |
|---|---|---|
| 1 | 美白默认强度 | **0.35**（0=不改，1=最强） |
| 2 | 美白时降饱和 | **系数 1 - 0.2×s**，s=0.35 时保留 93%（降 7%） |
| 3 | 眼睛/嘴唇排除 | YuNet 5 点画椭圆并外扩；眉毛按眼距比例估。阶段 8 换部件 mask，接口不变 |
| 4 | 参数单位 | 所有算子 `strength ∈ [0,1]`；色温/色调例外，`[-1,1]` |
| 5 | `region` 默认 | `whiten` 默认 `skin`，其余默认 `all` |
| 6 | oneclick 链路 | 磨皮 0.7 + 美白 0.35，长边 <1024 才超分（阶段 8 接线） |

这些值现在同时存在于三处，改动时必须一起改：

- Rust `guard.rs`：`Op::default_strength()`、`clamp_for_op()`
- Python `whiten.py`：`DEFAULT_WHITEN_STRENGTH`、`WHITEN_DESAT_AT_FULL`
- 本文档

## 2. 美白算法

`whiten.py` 在计划里只写了"肤色 mask + 导向滤波 + 亮度 S 曲线 + 光源估计"，
落地时拆成六步：

1. **肤色 mask**：`YCrCb ∩ HSV`（复用 `metrics.skin_mask`），再做开闭运算。
2. **限制到人**：有人脸框时与"外扩 40% 的人脸框"取交，覆盖脖子/耳朵、挡住背景。
3. **扣五官**：每张脸的 5 点画椭圆——双眼、眉毛（眼睛上方 0.30×眼距处估）、
   嘴唇（嘴宽 0.6 半轴）；膨胀 5px 留安全边。
4. **高频分离**：`base = guided_filter(L, L, r, eps)`，`detail = L - base`。
   `r = min(h,w)/90`，`eps = (0.06×255)²`。自导向滤波用 `cv2.boxFilter` 实现，
   不依赖 opencv-contrib。
5. **提亮曲线**：`t' = t^gamma`，`gamma = 1 - 0.25·s_eff`（最低 0.75）。
   锚定 0 和 100，所以高光不会被推爆；中间调提亮最多。
   再叠回 `detail × (1 - 0.15·s_eff)`，保留毛孔/纹理。
6. **降饱和**：Lab 的 a/b 乘 `1 - 0.2·s_eff`。s=0.35 时正好是 0.93。
7. **羽化与合成**：mask 用 `sigma = max(1.5, min(h,w)×0.004)` 羽化，权重
   < 0.002 清零；最终掩膜内混色、掩膜外**整像素拷贝原图**。

为什么用 gamma 而不是"S 形曲线"：S 曲线会同时压暗部、提中间、压高光，对已经
偏暗的肤色容易越修越脏；gamma 只提中间调、锚定两端，更接近"匀肤"的目标。
高光保护靠锚定 1.0 完成，不额外加曲线段。

## 3. 光源估计

只靠肤色区暖度会把所有照片判成暖光（肤色本身就暖）。实测 `samples/face_test.jpg`
肤色区 r/b≈1.18、暖度 0.20，属于正常。所以两路取交集：

- **主判据**：高光白片。取 `V≥235 且 S≤45` 的像素（不足 0.2% 时退到最亮 1%），
  算 `r/b`。
- **辅助判据**：肤色区暖度 `(r-b)/(r+b)`，要求同时 ≥0.18。
- **混合光**：把画面切四象限，只统计肤色像素足够的象限；暖度极差 ≥0.22 判混合。

| 情况 | 条件 | 强度系数 | 警告 |
|---|---|---|---|
| 中性 | 默认 | 1.00 | 无 |
| 暖光 | 高光 r/b ≥1.32 且暖度 ≥0.18 | 0.60 ~ 1.00（超阈值越多压得越狠，地板 0.60） | "暖光（高光 r/b=…），美白强度自动降到 …%" |
| 冷光 | 高光 r/b ≤0.92 | 0.85 | 有 |
| 混合 | 四象限极差 ≥0.22 | 0.75 | 有 |

暖光样例（`samples/face_test_warm.jpg`，把蓝通道压到 72%）：高光 r/b=2.15，
factor=0.60，`applied_strength` 从 0.35 降到 0.21，警告里写明原因。

## 4. 算子清单与公式

内部统一在 **float32 Lab** 上做；L∈[0,100]，a/b∈[-127,127]（OpenCV 浮点约定）。
只改 L 的算子不会动色相，避免调亮度把肤色带偏。

| 组 | 算子 | 实现 | 参数 |
|---|---|---|---|
| 影调 | `brighten` | `L += 18s·(1-0.3L/100)` | s∈[0,1] |
| | `curve` | 控制点 → 单调三次插值（Fritsch–Carlson）→ 256 LUT → 作用 L | ≤8 点，x 严格递增 |
| | `levels` | 肤色区 0.5%/99.5% 分位拉伸，按 s 混合 | s |
| | `contrast` | `L = 50 + (L-50)(1+0.6s)` | s |
| | `dodge` | 只提暗部：`L += 14s(1-L/100)^1.5` | s |
| | `burn` | 只压亮部：`L -= 14s(L/100)^1.5` | s |
| 色彩 | `saturate` | Lab 的 a/b 乘 `1+0.6s` | s |
| | `temperature` | `b += 14t, a += 3t`，正暖负冷 | t∈[-1,1] |
| | `tint` | `a += 12t`，正洋红负绿 | t∈[-1,1] |
| | `hsl` | HSV 色相带内按 smoothstep 权重旋转 `H += shift·s·w` | `options:{hue,width,shift}` |
| | `whiten` | 第 2 节 | s |
| 质感 | `clarity` | L 通道大半径 unsharp（sigma=短边 1.2%），amount 1.2s | s |
| | `texture` | L 通道 sigma=1.0，amount 1.0s | s |
| | `sharpen` | L 通道 sigma=0.8，amount 1.4s | s |
| | `denoise` | 双边滤波 d=7 | s 控制 sigmaColor |
| | `smooth` | 双边滤波 d=9，按 0.8s 混合 | s |

`hsl` 没有 `shift` 直接报 `bad_request`，不静默空转。`curve` 控制点只允许
`curve` 算子，其它算子带了报错。未知 `options` 键也报错——拼错参数不能让
agent 以为"已经改了"。

**未开放（3 个）**：`blemish_remove`（要 RetouchNet inpaint）、`crop` / `rotate`
（几何，阶段 13）。这些在 Rust 里直接 501，不消耗变更配额。
`teeth_whiten` / `eye_brighten` 已在阶段 7 上线，见 [09-teeth-eyes.md](09-teeth-eyes.md)。

## 5. 零改动是怎么保证的

`roi_outside_identical` 要求掩膜外**一个像素都不能变**。这里有三处坑：

1. **浮点色彩往返有误差**。`BGR(uint8)→Lab(float)→BGR` 最大差 1（实测 0.91）。
   所以不能"整图转换再混合"，而是：
   ```python
   out = img.copy()
   out[sel] = rint(layer[sel])   # 只写掩膜内
   ```
   掩膜外根本没被赋值。
2. **羽化尾巴会越界**。mask 权重 1/255 的像素四舍五入后也可能差 1。所以
   `_feather` 把权重 <0.002 清零，保存 mask 时把所有 >0 的像素写成 255。
   QC 读 mask 用 `>127`，这样"会被碰到的像素"全部落在 mask 内。
3. **strength=0 提前返回**。不建 mask、不转色彩空间，直接 `img.copy()`。
   `changed_px == 0`，不是"转一圈回来碰巧相等"。

## 6. 接口

### `POST /whiten`

```json
{"image_id": "...", "strength": 0.35, "region": "skin", "face": "auto"}
```

- 门禁 reject 直接 422，不落产物。
- 返回里带 `light`（cast / factor / warmth / highlight_ratio / warnings）、
  `mask_coverage`、`changed_px`、`faces`，以及**自动 QC 摘要** `qc`。

### `POST /op`

```json
{"image_id": "...", "op": "curve", "strength": 0.8,
 "curve": [[0,0],[0.5,0.62],[1,1]]}
```

```json
{"image_id": "...", "op": "hsl", "strength": 0.8,
 "options": {"hue": 20, "width": 80, "shift": 8}}
```

- `op` 必须在白名单且 `Op::implemented()`；未开放算子 501。
- `strength` 按算子钳制：色温/色调 `[-1,1]`，其余 `[0,1]`；不传用默认值
  （whiten 0.35，temperature/tint 0，其余 0.5）。
- `region`：`skin` / `face` / `all` / `box:x,y,w,h`（归一化）。`teeth` /
  `teeth` / `eye_white` / `lips` 依赖 FaceMesh，阶段 7 已上线；区域不匹配会报
  `bad_request`。
- 成功后自动跑 QC，**只报告不阻断**：调色本来就可能让 `color_shift` 超阈值，
  那是意图不是失败。

## 7. 这一轮修掉的四个问题

### 7.1 undo 清空 masks 会让 QC 误报

第 5 阶段的做法是 undo 时清空整个 masks 目录。但阶段 6 的 QC 依赖 mask 判断
"该变哪里"：回退到某个历史产物后，如果它的 mask 也被删了，QC 只能比整图，
报出几万像素"越界"。

改成 **mask 文件名带产物序号**（`01_skin.png`、`02_brighten.png`），undo 只删
序号大于新指针的 mask，保留目标产物自己的那一张。`Artifact.mask` 同时置空被删
掉的那些。测试 `undo_keeps_target_mask_and_drops_newer_ones` 守着。

### 7.2 参数错误也消耗变更配额

`/op` 先扣配额再调 worker；worker 校验失败（例如 hsl 缺 shift）时没有产物，但
配额已经花了。现在失败分支退还：`Quota::refund_change(op)` /
`refund_upscale()`。实测：一次失败的 hsl 后 `changes_used` 仍为 0，产物 0 个。

### 7.3 GET /qc 拿不到人脸，假面检查被跳过

自动 QC 会把 worker 返回的 `faces` 传进去，但 `GET /qc` 没有人脸数据，于是
`plaster_face` 一直 `skipped`，还把自动 QC 的结果覆盖成"跳过"。

现在会话里存 `faces_data`（最近一次检测结果），`/analyze`、`/whiten`、`/op`
都会更新；`GET /qc` 带上它。实测同一张图：自动 QC 与 `GET /qc` 的
`plaster_face` 都是 `pass 0.254`。

### 7.4 全局调色被门禁误伤

`ensure_op_allowed` 原来对**所有**算子都检查 gate reject。一张没有脸的图做
`brighten` 会被拒绝，这是错的。现在只有依赖人脸的 `region`（skin/face/teeth/
eye_white/lips）才吃门禁；`all` 与 `box` 不受影响。

## 8. 验收证据

在 `samples/face_test.jpg`（512×512，YuNet 检出 1 张脸）上：

| 项 | 结果 |
|---|---|
| 尺寸 | 512×512 不变 |
| `roi_outside_identical` | **0**（自动 QC 与 `GET /qc` 都是 pass） |
| `plaster_face` | pass，ΔE00 0.254（阈值 4.0） |
| `color_shift` | pass，ΔE00 1.531（阈值 6.0） |
| `detail_loss` | pass，0.9888 |
| 改动像素 | 58,395（22.3%），mask 覆盖 25.9% |
| 耗时 | 0.16–0.18s（含读写） |
| 眼睛/嘴唇 | 5 点处 mask=0，像素零变化；鼻尖 mask=255 |
| `strength=0` | `changed_px=0`，逐像素一致 |
| 暖光样例 | cast=warm，factor=0.60，applied 0.21，带中文警告；QC pass |

测试：

- Python **97 项**全过（新增 `test_ops.py` 24 项；全部算子 strength=0 恒等、
  掩膜外零改动、五官排除、光源三态、色温/色调方向、曲线单调、区域解析、
  错误参数拒绝、mask 文件只有 0/255）。
- Rust **75 单测 + 8 集成**全过，0 warning；新增集成用例
  `whiten_and_ops_end_to_end`（真实 YuNet + 真实文件）。
- HTTP 冒烟：`/whiten`、`/op`（brighten/curve/hsl/contrast/box/whiten=0）、
  `GET /qc`、undo 后 QC 仍带 mask、失败不占配额、未开放算子 501。

## 9. 双平台

- 所有路径仍走 `np.fromfile/imdecode`，中文路径安全。
- 没有 shell / 进程调用；`boxFilter` / `bilateralFilter` / `GaussianBlur` 都是
  OpenCV 自带，Windows 与 Linux 行为一致。
- 浮点 Lab 的约定在两端相同；测试断言的是数值区间，不依赖平台。
- 唯一新增的系统依赖是 numpy/cv2，早已在 `requirements.txt` 里。

## 10. 还没做

- 阶段 7 的牙齿/眼白：已上线，见 [09-teeth-eyes.md](09-teeth-eyes.md)。
- `blemish_remove`：复用 RetouchNet 的 inpaint，等阶段 7/8 接。
- 几何算子 `crop` / `rotate`：会改画布，要按 PLAN 的"只在 original 上做一次 +
  清空 masks/产物"实现，留给阶段 13。
- QC 阈值仍是阶段 3 的经验值；等阶段 16 用真实样片回标。
