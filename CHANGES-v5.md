# v4 → v5 变更清单

一句话：**小模型只管"改"，新增一层确定性 QC 管"验"，VLM 从"看整图"改成"看裁片"。**

## 新增（9 项）

1. **确定性 QC 工具集**（`worker/whiten_worker/qc.py`）
   - `roi_outside_identical` / `oversmooth` / `seam` / `plaster_face` / `color_shift` / `clipping` / `noise_sigma` / `detail_loss` / `size_match`
   - 纯 numpy+cv2，单张 2048 图 < 1s，不加载任何模型
   - 每项给 `value / threshold / status / hint`，末尾给 `suggest`（修正建议）

2. **出图前门禁**（`gate.py`）
   - 人脸框短边 ≥ 120px 且占长边 ≥ 3%、|yaw| ≤ 25°、|roll| ≤ 20°、眼开合 ≥ 0.35
   - 三档：pass / warn / reject；reject 在做事之前拦掉

3. **身份一致性闸门**（`identity.py`）
   - ArcFace `w600k_mbf.onnx` + `onnxruntime`，13MB，常驻
   - 不装 insightface 包（避开 Windows C 扩展坑），5 点对齐自己实现
   - 对齐失败返回 `aligned:false`，不假报通过
   - GPEN 必过；cosine < 0.72 回退

4. **100% 局部裁片**（`crop.py` + `GET /crop/{id}`）
   - VLM 只看人脸 512px 100% 裁片，不再看 1024 长边整图缩放

5. **算子白名单 6 → 21**
   - 影调：brighten / curve / levels / contrast / dodge / burn
   - 色彩：saturate / temperature / tint / hsl / whiten
   - 质感：clarity / texture / sharpen / denoise / smooth / blemish_remove
   - 局部：teeth_whiten / eye_brighten
   - 几何：crop / rotate（仅 original、每会话 1 次、执行后清空 masks）
   - 统一 `region` 参数：skin / face / teeth / eye_white / lips / all / box

6. **牙齿美白 + 眼白亮眼**（`teeth.py`）
   - 不加模型：FaceMesh 内唇多边形缩 15% + HSV 高白阈值抠牙；虹膜环外到内眼线抠 sclera

7. **会话 undo**（`POST /session/{id}/undo`）
   - 只回退指针不删产物，冷区自动取回

8. **QC 汇总层**（`backend/src/qc.rs`）
   - Rust 不重算，按产物类型选检查项、比对阈值、记历史、给"这步比上步好在哪"

9. **配额双轨**
   - 变更类 12 次/图；检查类（qc/diff/identity/crop/metrics/preview）不计变更配额，限 60 次

## 改动（6 项）

1. **§2 method 清单** 17 → 21：加 `qc` / `diff` / `identity` / `crop`
2. **§5.2 端点** 加 5 个：`GET /qc/{id}`、`POST /diff`、`POST /identity`、`GET /crop/{id}`、`POST /session/{id}/undo`，另补 `POST /restore`
3. **§7.2 常驻池**：identity 固定热（13MB，占槽不参与淘汰）；GroundingDINO / SlimSAM 基础分为 0，只在 `ground` 时临时升分；QC/gate/crop/diff 走独立快通道，不排模型队列
4. **§8 自检闭环**改写：先 qc 数字 → fail 按 suggest 改 → 全 pass 但主观不确定才 crop + VLM；qc 有 fail 时禁止先看图
5. **§8.2 工具预算**："单次最多 8 次" 改为双轨（变更 12 / 检查 60 / VLM 3）
6. **§10 阶段** 13 → 16：QC 提前到阶段 3（先于所有图像功能）、新增阶段 7（牙齿/眼白）、新增阶段 11（identity），最后加阶段 16 阈值回标；原验收标准全部改成 QC 数字断言

## 保留（按你的要求）

- GroundingDINO-tiny + SlimSAM **不砍**，模型表保留，但懒加载、不预热、基础分为 0
- MUSIQ 保留，但明确**只作参考分、不作闸门**
- GPEN 保留。**v5.1 起开关不写死：改成 agent 规划时决定**（见下）

---

# v5 → v5.1 变更清单

一句话：**人脸修复（GPEN）的开关从 `.env` 的固定规则，改成 agent 规划时的决策；Rust 退到只做安全校验。**

## 改动（6 处）

1. **§7.6 重写**：`RESTORE_ENABLED=on/off` → 三态 `RESTORE_POLICY=agent|off|always`，默认 `agent`
2. **§8.4 新增**「决策权与安全边界」表：超分 / GPEN / 强度 / 算子 / 导出，谁定 + Rust 硬约束各一列；原则是"agent 有决策权，没有豁免权"
3. **§5.2**：`restore` 进算子白名单（局部组），补 `POST /restore` 端点；配额 1 次/会话；调用必须带 `reason`
4. **§10 阶段 12**：验收从"默认关闭"改为"`agent` 下能自主发起、`off` 下返回 `restore_disabled`、identity 不过自动回退"
5. **§11 风险**：GPEN 内存行改为"不进常驻池"；新增"agent 滥用 restore"与"决策与用户意图对不上"两行
6. **§12**：人脸修复改为"agent 按图决定的选项，不进 oneclick 链路"

## 安全网（开关交给 LLM 后仍然保留的硬约束）

| 闸门 | 作用 |
|---|---|
| `gate` ≠ reject | 脸太小/太侧，根本不让它开 |
| identity 参照必须存在 | 没有原图人脸就无法判"是不是本人" |
| identity cosine < 0.72 自动回退 | 修完像别人，Rust 直接撤，agent 改不了 |
| 1 次/会话配额 | 不让它反复试生成式 |
| `reason` 落盘 | 事后能查它当时凭什么开的 |
| `RESTORE_POLICY=off` | 用户一个总闸全关掉 |
