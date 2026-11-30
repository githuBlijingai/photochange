# 阶段 8：部件定位 + oneclick

两个东西一起做：**定位**（这张脸的五官/皮肤/头发在哪）和 **oneclick**（一次请求把
确定性精修链路跑完，每步都过 QC）。

## 1. 部件定位：BiSeNet 19 类 ONNX

### 为什么不是 PLAN 里点名的 SegFormer

PLAN 第 4 节写 `jonathandinu/face-parsing`（SegFormer 19 类，估 ~60MB）。实测：

| 项 | SegFormer（PLAN 点名） | BiSeNet ONNX（最终采用） |
|---|---|---|
| 权重 | **338MB**（.bin + .safetensors 各 338MB） | **53MB** |
| 512 输入推理 | **9–13s**（4 核） | **0.3–1.0s** |
| 依赖 | transformers + torchvision 预处理（本机没装，走 PIL 后备） | 只用 `cv2.dnn` |
| 能不能进 git | 超过 GitHub 单文件 100MB，进不去 | 可以 |

同类 19 类分割，10 倍速度和 1/6 体积，代价是要按 BiSeNet 的**下标**映射类别
（不能按名字索引）——这条记成 D-025。

### 类别与部件

BiSeNet 固定 19 类顺序：

```
0 background 1 skin 2 l_brow 3 r_brow 4 l_eye 5 r_eye 6 eye_g(眼镜)
7 l_ear 8 r_ear 9 ear_r 10 nose 11 mouth(口腔) 12 u_lip 13 l_lip
14 neck 15 neck_l 16 cloth 17 hair 18 hat
```

部件是合并出来的（`parse.PARTS`）：

| 部件 | 合并的类别 | 用途 |
|---|---|---|
| `skin` | skin + nose + neck + neck_l | 美白/磨皮要覆盖脖子 |
| `face` | skin + nose + 双眼 + 双眉 + 唇 + 口腔 + 双耳 | `region=face` |
| `eyes` / `brows` / `lips` | 对应类别 | 局部算子 |
| `teeth` | mouth（口腔） | 牙齿在里头；**精细牙齿仍用阶段 7 的内唇多边形** |
| `hair` / `neck` / `cloth` / `ears` | 对应类别 | 构图与背景判断 |

后处理按 PLAN 6.2：合并 → **最大连通域**（去零星噪点）→ 膨胀 3px → 高斯羽化，
落盘 `masks/parse_<part>.png`（不带产物序号：它不是某个产物的派生物）。

### 验收

`samples/smile_cc0.jpg`（340×340，真 HTTP `/parse`）：

| 部件 | 覆盖率 | 像素 |
|---|---|---|
| skin | 26.58% | 30722 |
| face | 20.96% | 24225 |
| hair | 15.42% | 17823 |
| neck | 7.28% | 8413 |
| lips | 0.94% | 1086 |
| teeth（口腔） | 0.68% | 782 |
| eyes | 0.15% | 174 |
| brows | 0.21% | 248 |

耗时 **0.223s**。落点见下图（黄=skin，蓝=hair，红=eyes，品红=lips，绿=teeth）：

![部件 mask](img/part-mask.png)

`/parse` 不产生产物、不动指针，只占检查额度，可以反复调用。

## 2. oneclick：一条链路、每步过 QC

### 链路

```
分析/门禁 →（长边 < 1024 且还有超分额度）超分 → 磨皮 0.7 → 美白 0.35(region=skin)
```

- 门禁 `reject` 直接 422，一个产物都不落。
- 超分按需：`upscale_below` 默认 1024，传 0 关闭；额度用完只是跳过，不阻断。
- 磨皮/美白复用 `/retouch`、`/whiten` 的同一套 worker 方法，参数可覆盖
  （`degree` / `strength`）。

### 每步先暂存、QC 通过才提交

和 D-023 的暂存机制是一套：

```
begin_artifact → worker 生成 → 该步 QC → pass: commit_artifact
                                        → fail: discard_staging（指针不动）
```

任一步 fail：停止后续步骤，返回 `pass:false`、`stopped.step`、`stopped.suggest`，
会话停在上一个合格产物上（**失败的图不会留在 artifacts 目录**）。

### 两条不比不可比的规则

1. **超分不传参照图**：分辨率变了，`size_match` 会误报 fail（第一版就是这么挂的）。
2. **超分忽略 `clipping`**：截断比例是"这张图自己的高光占比"，和原分辨率不可比；
   否则亮背景图每次超分都会被判 fail（实测阈值 0.5%，挂了两次）。步骤返回里的
   `ignored` 字段会写明忽略了哪项，原始 QC 数字仍然完整返回。

其余步骤（磨皮/美白）同尺寸，`roi_outside_identical`、`oversmooth`、`plaster_face`
等全部生效。

### 配额

整条链路只占 **1 次变更**（不是每步一次）；内部超分只占"超分 1 次/图"。
被门禁拒绝时一次都不扣。

### 验收（HTTP 层，真 worker）

| 场景 | 结果 |
|---|---|
| `face_test.jpg`，`upscale_below=0` | `pass:true`，2 步（retouch/whiten）都带 QC，`pointer 2`，`changes_used 1`，最终 `/qc` pass |
| `smile_cc0` + `strength=1.0` | `pass:false`，停在 `whiten`；`color_shift 9.878`、`plaster_face 7.432`；建议 `whiten strength 0.5`；`pointer 1`（只留磨皮产物），失败产物已删，`changes_used 1` |
| 无人脸图 | 422 `gate_rejected`，`pointer 0`、0 产物、`changes_used 0` |
| `face_test.jpg` 默认（长边 512 < 1024） | 自动超分到 2048，再磨皮/美白；见下表 |

### 冒烟数字（`face_test.jpg`，默认参数，真 HTTP）

512 长边 < 1024 → 自动超分 2048，再磨皮、美白。整条 **212.1s**、`pointer 3`：

| 步骤 | 耗时 | QC 关键项 |
|---|---|---|
| upscale | 201.2s | `seam 1.0` pass；`clipping 1.23%` fail（**按规则忽略**，`ignored:["clipping"]`）；noise info |
| retouch | 3.35s | `roi_outside_identical 0`、`oversmooth 1.0191`、`detail_loss 1.0`、`color_shift 0.254` |
| whiten | 7.40s | `roi_outside_identical 0`、`plaster_face 1.559`、`color_shift 1.72`、`detail_loss 1.0001` |

超分占掉了 95% 的时间（Swin2SR 4 核 CPU），后面两步在 2048 上仍然很快；
这正是"超分只在长边明显不足时做一次"的原因。

### 这一阶段踩到的坑

1. **SegFormer 不对路**：PLAN 写的模型 338MB、9–13s、还要 torchvision → 换 BiSeNet（D-025）。
2. **`.handle` 不是 dict**：池的 `ensure()` 返回 `Entry`，`parse_parts` 直接下标就
   抛 `'Entry' object is not subscriptable`——加载器约定是"句柄存在 Entry.handle 里"。
3. **retouch 的 `faces` 是数量**：它返回 int，直接塞给 QC 的 `faces` 参数会抛
   `'int' object is not iterable`；只有数组才转发。
4. **超分不能带参照**：第一版把上一版当 ref，2048 vs 512 → `size_match fail`，
   超分成功却被判失败。
5. **clipping 不可比**：修完参照后 `clipping 1.23%` 又挂了一次——截断比例是
   图自己的属性，跟分辨率有关，超分步骤忽略它（`ignored` 里写明）。

### 已知边角

- `teeth` 部件来自 BiSeNet 的"口腔"类，只适合判断位置；真正美白牙齿仍用阶段 7 的
  内唇多边形（更贴合牙齿）。
- `/parse` 不落产物、不进 undo 栈，mask 文件是"当前图的一份标注"，图变了会重写。
- oneclick 整体可 undo（一步回到原图），但不能逐步回退中间步骤——中间产物不对外暴露。
