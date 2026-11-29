# 记忆层

对应 PLAN 第 12 节与阶段 17。目标：**让一次的经验变成下一次的先验**，同时不能
让一条坏经验污染后续所有任务。

## 三层与落点

| 层 | 存哪里 | 谁写 | 现状 |
|---|---|---|---|
| 工作记忆 | `sessions/{uuid}/meta.json` | Rust | ✅ 已有（产物链、指针、配额） |
| 工作记忆·试验记录 | `sessions/{uuid}/attempts.jsonl` | Rust | ⬜ 等算子落地时一起写 |
| 任务记忆 | `memory/fingerprints.json` | Rust | ✅ |
| 长期经验 | `memory/experience.json` + `memory/tasks.jsonl` | Rust 计算，agent 补 reason | ✅ |

`attempts.jsonl` 暂时没做：它记录的"每次变更的参数与 QC 结论"要等算子真的能跑
才有内容，现在写只会是一堆空行。等阶段 5/6 一起补。

## 数据形状

### 指纹

```json
{
  "0000000000000000": {
    "key": "0000000000000000",
    "kind": "image",
    "width": 2048, "height": 1365,
    "first_seen": "...", "last_seen": "...",
    "uses": 3,
    "last_params": {"op": "whiten", "strength": 0.4},
    "last_outcome": "pass",
    "last_qc": null
  }
}
```

### 经验

```json
{
  "id": "rule_90251ba9",
  "tags": ["oversmooth_fail"],
  "action": {"op": "retouch", "degree": 0.5},
  "n": 3, "success": 3, "fail": 0,
  "model_set": "0.1.0",
  "qc_version": "2026-11-27",
  "created_at": "...", "updated_at": "...",
  "note": "磨皮降强度有效"
}
```

匹配规则：查询带一组 tags，**按 tag 重合度**排序，重合相同再看置信度，取前 3。
不做语义模糊匹配——宁可少给，不要给错。

## 五条硬规矩怎么落地的

| 规矩 | 代码位置 | 表现 |
|---|---|---|
| 记忆是数据不是指令 | `Hint` 结构 | 每条必带 `source` / `n` / `confidence` / `advisory_only` |
| n<3 只展示不推荐 | `hints::MIN_SAMPLE` | `advisory_only=true` + reason "样本只有 N 条" |
| 失败经验优先 | `record()` | `success:false` 同样累加 `fail`，不降权 |
| 客观事实 Rust 记 | `record()` | qc / identity / 耗时由调用方（Rust）填，agent 只填 `reason` |
| hints 最多 3 条 | `hints::MAX_HINTS` | 硬截断 |

## 冷启动与陈旧

**冷启动**不是返回空数组，而是：

```json
{"available": false, "cold_start": true, "reason": "冷启动：记忆库还没有任何样本，按默认参数开始即可"}
```

理由很实际：`hints: []` 会被 agent 理解成"没有建议"，而 `available:false + reason`
会被理解成"现在别指望记忆，按 QC 数字来"。

**陈旧**靠版本绑定：每条规则记 `model_set` 与 `qc_version`。任一不匹配时该条
降级为 `advisory_only: true`，并在 reason 里写明"经验产生于旧版本"。

标定 QC 阈值后只需要改 `QC_VERSION` 常量，全库经验立刻失效，不需要手动清理。

## 隐私

`memory/` 里**只有哈希与统计**：

- 不存图（连缩略图都没有）
- 不存 `sessions/` 的绝对路径
- `image_id` 是 uuid，不是文件名

测试 `tasks_file_has_no_image_bytes` 会断言 `tasks.jsonl` 里没有 `base64`、
没有 `sessions/`。

整库可以随时删掉重建，不影响 `sessions/` 里的产物。

## 踩坑

### 1. 置信度显示精度

`hints` 里 `confidence` 做了三位小数取整（给 agent 看的），但测试直接拿
`5.0/7.0` 比 `1e-6` 精度，必挂。改成 `1e-3` 容差，并把"三位小数"写进断言消息。

### 2. 回滚测试自己踩了自己的坑

测试里先 `record(tags=["bad"], action=retouch)` 又 `record(tags=["bad"], action=whiten)`。
两条规则 tags 相同但 action 不同——按设计就该是两条。于是 rollback 只删掉一条，
`remaining_rules` 是 1 不是 0。

这其实反过来验证了设计：**tags 相同但动作不同，必须分开统计**，否则"降磨皮强度"
和"降美白强度"会被混成一条经验。

## 验证

```bash
cargo test                     # 63 单测 + 6 集成
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .   # 17 项
```

HTTP 冒烟（真服务）：

| 场景 | 结果 |
|---|---|
| 空库 `GET /memory/hints` | `available=false, cold_start=true`，理由明确 |
| 同标签记录 3 次 | `rule_n` 1→2→3，置信度 0.667→0.75→0.8 |
| n=3 后查询 | `advisory_only=false`，可以推荐 |
| 同图二次进入（worker 真算 phash） | 命中指纹 hint + 经验 hint，建议参数一致 |
| `GET /memory/stats` | rules/fingerprints/tasks/hit_rate/top_tags 齐全 |
| `POST /memory/rollback` | 删除单条，再查变成"没有匹配" |
| 文件内容 | `grep base64\|sessions/` → 0 |

## 还没做的

1. **`face_hash`**：同一个人不同照片的指纹，要等阶段 11 的 ArcFace 落地。
2. **`attempts.jsonl`**：等算子能跑。
3. **自动写记忆**：现在 `POST /memory/record` 由调用方显式触发。算子落地后应在
   导出时自动调用，agent 不需要"记得写记忆"。
