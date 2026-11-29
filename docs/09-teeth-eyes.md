# 阶段 7：牙齿美白 + 眼白亮眼

这两个功能是"精修感"的门面，但计划里明确**不加模型**：几何来自 FaceMesh，
颜色来自 HSV。本阶段把 FaceMesh 提前接进来，牙齿/眼白都只做 mask + 提亮，
失败时直接拒绝，不猜。

## 1. 为什么 FaceMesh 提前到阶段 7

PLAN 第 10 节把 FaceMesh 排在阶段 10，但阶段 7 的牙齿/眼白需要内唇轮廓和虹膜。
YuNet 只有 5 个点（双眼、鼻尖、两个嘴角），画不出内唇和眼睑环。

所以本阶段只把 **FaceMesh 关键点** 提前实现，MUSIQ 质量分、gate 的 yaw/roll 接线
仍然留在阶段 10。`landmarks.py` 现在同时提供 `yaw / roll / eye_open`，
阶段 10 直接拿来用，不用重写。

## 2. 模型与运行时

| 项 | 值 |
|---|---|
| 文件 | `models/facemesh/face_landmarker_478.onnx` |
| 大小 | 4.7MB（池里按 10MB 保守计） |
| 输入 | 256×256 RGB，`[0,1]`，CHW |
| 输出 | `landmarks (1,478,3)` 像素坐标 + `score` logit |
| 来源 | Google MediaPipe（Apache-2.0）；ONNX 由 [yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx) 导出并验证与官方实现一致 |
| SHA-256 | `111795f8703cdeb6d0c68a9f3cc966a0f23f8786bb00f4577a11f461fc4276ac` |
| 运行时 | `cv2.dnn.readNetFromONNX`，不装 onnxruntime，不装 mediapipe |

**为什么不直接 `pip install mediapipe`**：它会依赖 `opencv-contrib-python`，和项目
已有的 `opencv-python-headless` 抢同一个 `cv2` 包，Windows 上尤其容易变成
"导入成功但行为异常"。ONNX + OpenCV DNN 只多一个 4.7MB 文件，两个平台同一套代码。
这条记成 D-019。

模型走常驻池（`registry` 里的 `facemesh`），`loaders.py` 注册加载器；牙齿/眼白
执行时 `ensure("facemesh")`，`/pool` 能看到它，TTL 到期照常卸载。

## 3. ROI：MediaPipe 的配方

以人脸框长边 ×1.5 作正方形，按双眼连线旋转，直接 warp 到 256×256：

```python
side  = 1.5 * max(face_w, face_h)
angle = atan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x)
```

人脸框来自 YuNet。实测与 MediaPipe 自带 BlazeFace 的框有差异（YuNet 更贴脸），
但 478 点落点仍在 **6.5% 脸宽**内：`face_test.jpg` 上虹膜中心与 YuNet 双眼的
距离是 0.065 / 0.058 脸宽。够牙齿/眼白使用，就没有再引入第二个检测器。

单张脸推理 **6.7ms**（CPU，包含 warp 与坐标反变换）。

## 4. 牙齿 mask

流水线：

1. 内唇 20 点多边形，以质心为基准**外扩 15%**；
2. 裁掉区域底部 **30%**（下唇）；
3. 腐蚀 1px，去掉唇线；
4. HSV 取 `S≤100 且 V≥110` 的像素；
5. 开运算 2×2 + 闭运算 3×3；
6. 连通域过滤：面积 ≥6、宽 ≥1.5×高（牙齿是横向条带）；
7. 原始 mask ≥12 像素且覆盖 ≥2% 才认；否则返回零 mask。

**为什么不是计划里的"内缩 15%"**：实测窄笑时内唇多边形只有十几像素高，再向内缩
15% 会把整排牙齿裁掉，只剩下唇高光被选中——也就是"美白了下巴"。改成外扩 15%
再裁下唇后，`samples/smile_cc0.jpg` 的牙齿覆盖率 25.6%，mask 落在牙齿上，
嘴唇和舌头不进 mask。这条记成 D-021，对比图见下面的验收。

牙齿美白只动 Lab：`L += 14s`、`b -= 6s`（去黄），a 不动。默认强度 0.5。

## 5. 眼白 mask

1. 眼睑 16 点多边形，腐蚀 1px；
2. 减去虹膜圆（半径 = 虹膜 4 个边缘点的均值 ×1.30）；
3. 环内取 `S≤90 且 V≥90`；
4. 开/闭运算 + 连通域（面积 ≥4）；
5. 双眼取并集；**任一眼**覆盖 ≥2% 且总像素 ≥6 才认。

眼白提亮只动 `L += 8s`，a/b 完全不动——"只提亮不改色相"是硬要求。

## 6. `lips` 区域

外唇 20 点多边形减内唇 20 点多边形，得到可见唇部。阶段 7 没有算子专门用它，
但 `region=lips` 已经可用（例如 `saturate`），为后续唇色调整留好接口。

## 7. 失败语义

| 情况 | 错误码 | HTTP |
|---|---|---|
| FaceMesh 权重缺失/加载失败 | `model_unavailable` | 503 |
| 人脸太侧/遮挡，478 点不可用 | `landmark_failed` | 422 |
| 闭嘴、牙齿被挡 | `no_teeth` | 422 |
| 闭眼、眼白被挡 | `no_sclera` | 422 |
| `teeth_whiten` 传了 `region=all` | `bad_request` | 400 |
| `eye_brighten` 传了 `region=teeth` | `bad_request` | 400 |

失败路径**不落产物、不退化成"随便涂一点"、也不占变更配额**。这条比"多改一点"
重要：眼睛和牙齿是最容易被看出假的地方。

## 8. 验收

### 牙齿（`smile_cc0.jpg`，340×340，张嘴）

| 项 | 结果 |
|---|---|
| 原始牙齿 mask | 145 px，占内唇候选区 **25.6%** |
| 羽化后触碰 | 567 px，实际改动 449 px |
| mask 位置 | 落在牙齿条带上，不碰嘴唇/舌头（见下图） |
| `L` 均值 | 112.98 → 119.33（s=0.7，+6.35） |
| `b` 均值 | 144.39 → 143.31（去黄，-1.08） |
| `roi_outside_identical` | **0** |
| 闭嘴样例 `face_test.jpg` | 422 `no_teeth`，0 产物，配额 0 |

![牙齿 mask](img/teeth-mask.png)

（红色为 mask，绿色为内唇候选区。样例：Wikimedia Commons 的
["Woman in bikini smiling.jpg"](https://commons.wikimedia.org/wiki/File:Woman_in_bikini_smiling.jpg)，
CC0，已裁成头肩图 `samples/smile_cc0.jpg`。）

### 眼白（`face_test.jpg`，512×512）

| 项 | 结果 |
|---|---|
| 原始眼白 mask | 112 px（双眼并集） |
| 羽化后触碰 | 346 px，实际改动 225 px |
| `L` 均值 | 144.38 → 147.63（s=0.8） |
| `a` 漂移 | -0.064 |
| `b` 漂移 | -0.020 |
| `roi_outside_identical` | **0** |

![眼白 mask](img/eye-mask.png)

### 测试

- Python **107 项**全过（新增 `test_teeth.py` 10 项：478 点/虹膜对齐、姿态、
  牙齿落点、闭嘴降级、区域强制、strength=0、眼白只动 L、嘴唇与牙齿不重叠）。
- Rust **75 单测 + 9 集成**全过，0 warning；新增 `teeth_and_eyes_end_to_end`。
- HTTP 冒烟：牙齿 200 + 自动 QC pass + ROI 0；闭嘴 422 `no_teeth` 且配额 0；
  眼白 200；区域错 400；`blemish_remove` 501；undo 后 QC 仍带目标 mask（ROI 0）。
- `/pool` 里 `facemesh` 加载后 `state=hot, size_mb=10`，TTL 可卸载。

## 9. 双平台

- ONNX 走 OpenCV DNN，Windows / Linux 同一份模型与代码；
- 不依赖 `mediapipe`、`onnxruntime`、任何 C 扩展编译；
- 路径仍是 `np.fromfile/imdecode`；FaceMesh 权重在项目内 `models/`。
- 注意：`cv2.dnn` 在 stderr 打一条 `Targets are not supported by the new graph
  engine` 的警告，是 OpenCV 5 的内部提示，不影响结果；worker 的 stderr 会把它
  记进日志，不会污染协议。

## 10. 还没做

- FaceMesh 的 `pose/eye_open` 还没接进 `/analyze` 与 gate（阶段 10）。
- `blemish_remove`（RetouchNet inpaint）与几何算子 `crop/rotate` 仍是 501。
- 牙齿/眼白的阈值是经验值，等阶段 16 用更多真实样片回标。
