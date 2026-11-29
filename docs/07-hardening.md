# 加固轮：把"同类错误"一次扫干净

上一轮修完四个坑之后，按**错误类型**做了第二轮排查，而不是等它们在下个阶段冒出来。

## 排查的六类

| 类型 | 症状 | 怎么找 |
|---|---|---|
| 约定混用 | BGR/RGB、xywh/xyxy | 抓两个模块交界处的参数 |
| 静默无效 | 跑通但结果没变 | 看中间量（mg）的方差 |
| 指标问错问题 | 指标本身没错，问的对象错了 | 问"这一步是不是它的错" |
| 状态悬空 | 产物/指针指向不存在的东西 | 想中断路径：断连、undo、并发 |
| 配置散落 | 同一个参数多处设置 | 搜关键字 |
| 平台假设 | 只在 Linux 成立 | 搜 `os.uname`、`/proc`、`resource` |

## 这一轮修掉的 6 个

### 1. 多脸时假面检查看错对象

`qc.run_checks` 里写的是 `faces[0]`，但"主角"应该是**面积最大的脸**。多脸合照里
第一张可能是背景路人，判断"脸颊和脖子色差"就完全错了。

改为 `max(faces, key=_bbox_area)`，并加了 `test_plaster_uses_largest_face`。

### 2. 客户端断开 → 产物悬空

超分/磨皮要跑几分钟。这段时间里如果用户关掉 TUI 或网络断，axum 会直接 drop 掉
handler future，**错误分支根本不会执行**——刚登记的产物就留在链上：指针指向一个
不存在的文件、尺寸是 0×0。

引入 `PendingArtifact`：登记产物时创建守卫，成功时 `commit()`，否则 Drop 时
自动 `discard_last_artifact()` + 存 meta。Drop 里只做同步操作，不碰 await。

### 3. 同一会话的并发请求交错

两个请求同时进同一个会话：第二个会看到第一个"已登记但还没写完"的产物，拿它当输入。
单用户场景下不常见，但双击 / 脚本重发就会触发。

给会话加了 `op_lock`（`tokio::sync::Mutex`），变更类请求先拿锁再干活。锁是跨
await 安全的，和内部的 `std::sync::Mutex` 职责分开：前者管"整个操作串行"，
后者管"读改状态的那一瞬间"。

冒烟：同时发两个磨皮请求 → 结果 624×940 / 624×940，产物链 `01_retouch`、
`02_retouch` 都在，尺寸都对。

### 4. undo 之后 mask 残留

`masks/skin.png` 是"最新一次操作"的派生物。undo 之后图像退回上一版，mask 却还是
新的——QC 会拿旧 mask 判新图，结果既可能误报也可能漏报，而且**看起来一切正常**。

`undo()` 现在会清空 masks。代价是后续算子要重算 mask，这是对的：宁可重算。

### 5. 超分的 tile 网格没存，HTTP 下 QC 从不查接缝

worker 的 `upscale` 已经回报了 `tiles`，但 Rust 只把它塞进响应里，没落到产物上。
于是 `/qc` 拿不到网格，而我们已经改成"没网格就不查接缝"——等于**超分产物从来没被
查过接缝**。

给 artifact 加了 `boundaries` 字段，超分时写入，`/qc` 时取出传给 worker。
现在超分后 `/qc` 会返回 `seam`。

### 6. 尺寸变了还在比"逐像素一致"

超分产物 2048、原图 512，`session_qc` 仍然拿原图当参照 → `size_match fail`、
`roi_outside_identical` 无意义。agent 会以为超分失败了。

加了 `reference_is_comparable()`：尺寸不同就**不传参照**，让那些检查直接缺席。

这里有个坑中坑：第一版我图省事，把 `ref` 指向产物自己——QC 会拿图和自己比，
`oversmooth` 1.0、`color_shift` 0，**静默报出完美分数**。这比误报更危险，因为
它会让人以为验过了。所以必须是"不传"，不是"传个等价物"。

## 还查了但没问题的

- 1×1 / 灰度 / 超宽 / 纯白 / 纯黑图跑 QC 与 gate：不崩，结论合理；
- 人脸框在四角 / 超出画面：ROI 裁剪正确，区域记录正确；
- 接缝检查传 `xs=[0]`、`xs=[199]`、空列表：不崩，返回 1.0；
- Windows：`resource` 导入失败已兜底、`os.uname` 只在 posix 分支、`/proc` 有存在性判断。

## 验证

```bash
cargo test                    # 68 单测 + 7 集成
cd worker && ../.venv/bin/python -m unittest discover -s tests -t .   # 73 项
```

HTTP 冒烟：

| 场景 | 结果 |
|---|---|
| 并发两个磨皮 | 都成功，产物尺寸正确，链完整 |
| 128→512 超分后 `/qc` | pass，只有 `seam`/`clipping`/`noise`，没有 `size_match` |
| 磨皮后 `/qc` | `roi_outside_identical` = 0 |
| undo | masks 目录清空 |
