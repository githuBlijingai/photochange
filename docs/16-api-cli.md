# 阶段 13：API 收口 + rt CLI + undo

PLAN 的验收：全部端点跑通；`rt` 非 0 退出码与中文错误提示正确；undo 能连续回退到
任一历史产物并正常导出。

这一阶段补上最后三个 agent 会用到的端点（`/export`、`/preview`、`/crop`），把
`rt` 从"占位输出"变成真正的 HTTP 客户端，并把 undo → export 的链路测穿。

## 1. 三个新端点

### `POST /export`

请求：

```json
{"image_id": "…", "force": false}
```

规则（PLAN 8.4）：

| 条件 | 行为 |
|---|---|
| 有人脸 | 必须 `identity(original, current)` 可对齐且 `pass=true`，否则 **422 `identity_failed`** |
| 没有人脸 | 跳过 identity（记录 `identity:null`），颜色类编辑仍可导出 |
| 当前产物 QC `pass=false` 且未带 `force` | **409 `qc_failed`**，message 列出 fail 项 |
| `force=true` | 只跳过 QC，**不能绕 identity** |
| 导出目标 | `renders/{image_id 前 8 位}_{pointer:02}_{kind}.png` |

- 导出不改会话、不动指针、不占变更配额；
- QC 优先用产物提交时挂的结论；没有（例如超分）就现跑一次不带参照的 QC
  （只查截断/噪声，避免尺寸或 ROI 误报）；
- 重复导出同一版会覆盖同名文件，路径稳定，agent 可以缓存。

### `GET /preview/{id}?max_side=1024`

- 整图长边缩到 `max_side`（只缩不放），写 `sessions/{id}/crops/preview_{seq}_{n}.jpg`；
- 返回 `path/width/height/scale/elapsed_ms`；
- 走 QC 快通道，检查类，不动产物。实测 `face_test` 512 图 18ms。

### `GET /crop/{id}?face=0&size=512&margin=0.35`

- 取第 `face` 张脸的 bbox（0 = 面积最大），向外扩 `margin`，裁切后缩放到长边 `size`；
- `size=0` 表示保持原始像素（真正的 100% 裁片，不缩放）；
- 返回 `path/width/height/scale/box`；
- 越界的 `face` 返回 400，且**参数校验通过才扣检查额度**；
- 走 QC 快通道。实测 `face_test` 人脸抠出 248×351 → 362×512，`scale 1.4587`，44ms。

VLM 自检看的就是 crop，不是整图缩放——整图缩到 1024 会把磨皮过度、接缝、色斑抹平。

## 2. `rt` CLI

实现文件：`backend/src/bin/rt.rs`（bin 名 `rt`）。HTTP 客户端用 `ureq`（纯 Rust TLS，
Windows/Linux 同一套，不引 reqwest/tokio 运行时）。

### 2.1 当前会话

`rt session samples/face_test.jpg` 会把 `{server, image_id}` 写进项目根目录的
`.rt-context.json`（`.gitignore` 已排除）。后续命令默认读它，不用重复传 id；
任何命令都可以用全局 `--image <id>` 覆盖。

### 2.2 退出码

| 情况 | 退出码 | 输出 |
|---|---|---|
| 成功 | 0 | 人类可读摘要，或 `--json` 的完整 JSON |
| 后端返回 4xx/5xx | 1 | stderr：`错误（HTTP 状态，code）：message` + `提示：hint` |
| 连不上 / 超时 / 响应不是 JSON | 2 | stderr：`连不上后端：...` |

### 2.3 冒烟证据（真服务，端口 18785）

```
$ rt health
state=ready worker=ready device=cpu restarts=0            # exit 0

$ rt qc
错误（HTTP 0，no_session）：还没有当前会话
提示：先跑 `rt session samples/xxx.jpg`，或加 --image <id>  # exit 1

$ rt session samples/face_test.jpg
image_id=26267180-… 512x512 faces=0 gate=-                # exit 0

$ rt analyze
verdict=warn
warning: 人脸偏侧 34°，牙齿/眼白定位会偏                    # exit 0

$ rt preview
path=…/crops/preview_00_1024.jpg 512x512 scale=1.0        # exit 0

$ rt crop --face 0 --size 512
path=…/crops/face0_00_512.png 362x512 scale=1.4587        # exit 0

$ rt export
path=…/renders/26267180_00_original.png pointer=0 512x512  # exit 0

$ rt op brighten --strength 0.1
op=brighten pointer=1 qc_pass=true                        # exit 0

$ rt undo
pointer=0 current=…/original.png                          # exit 0

$ rt undo
错误（HTTP 409，conflict）：已经在初始版本，没有可回退的产物   # exit 1

$ rt identity samples/face_test.jpg samples/face_test_warm.jpg
cosine=0.9672 pass=true aligned=true verdict=pass         # exit 0

$ WHITEN_SERVER=http://127.0.0.1:9 rt health
连不上后端：… Connection refused                          # exit 2

$ rt session samples/nope.jpg
错误（HTTP 404，not_found）：路径不存在：samples/nope.jpg    # exit 1
```

## 3. undo 链路

实现本来就在 `Session::undo`（只动指针、按序号清 mask）。这一阶段补的是端到端验收：

- `brighten` → `contrast` 后 pointer 2；
- undo → pointer 1，导出得到 `_01_brighten.png`；
- 再 undo → pointer 0，导出得到 `_00_original.png`；
- 在 pointer 0 再 undo → 409 `conflict`，不是 500。

测试 `undo_walks_back_and_still_exports` 覆盖整条链路；导出用 `force=true`，因为
brighten 0.1 的 QC 会有 clipping warn（warn 不 fail，但测试里看到的是真实结论）。

## 4. 未完成 / 延后

- **`POST /ground` 仍是 501**。GroundingDINO-tiny（690MB）+ SlimSAM（300MB）在本机
  跑不动：开发机只有 3GB 内存、约 1GB 可用，SAM 的 1024 输入编码器会 OOM。
  能力保留在 registry 与 PLAN 里，建议到目标 Windows 机（16GB）接；代码与验收都
  需要真权重跑过才算数，不能只写不验。`rt` 的命令表里本来也没有 ground。
- **队列优先级带 / 去重键**（PLAN 7.4）未做：当前"单模型 worker + QC 独立快通道"
  已满足交互路径（长任务不挡 QC）；优先级带与结果复用要等阶段 16 有真实耗时分布
  后再定，避免拍脑袋的阈值。
- Windows 仍未实机验证 `rt`（ureq 纯 Rust，风险低）。

## 5. 测试

```bash
# Rust：80 单测（lib 78 + rt 2）+ 27 集成（1 ignored）
cd whiten && cargo test

# 新增的 HTTP 用例
cargo test --test http_endpoints preview_and_crop -- --nocapture
cargo test --test http_endpoints export_checks -- --nocapture
cargo test --test http_endpoints undo_walks -- --nocapture
```

覆盖：

- preview/crop 落盘、尺寸、scale、越界 400、只占检查额度；
- export 的 identity 硬闸门、QC fail → 409、`force` 后 200、落在 `renders/`；
- undo 连续回退 → 每步导出 → pointer 0 → 再 undo 409。
