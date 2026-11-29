# 阶段 1：骨架 —— workspace / 配置 / 守卫 / 会话

验收目标（PLAN 第 10 节）：`cargo build` 通过；单测覆盖路径白名单、强度钳制、
配额、几何算子清空 masks。

## 做了什么

```
Cargo.toml             工作区 + 共享依赖版本
backend/
  src/lib.rs           模块导出 + 版本号
  src/config.rs        Config / RestorePolicy / 目录装配 / Python 解释器解析
  src/error.rs         统一错误 → {"error":{code,message,hint}}
  src/guard.rs         PathGuard / Op / Region / FaceSelector / Quota
  src/session.rs       会话、产物、指针、undo、几何重置、meta 原子写、尺寸探测
  src/api.rs           路由骨架（health / session / undo + 501 占位）
  src/bin/server.rs    监听、graceful shutdown
  src/bin/rt.rs        子命令契约（阶段 13 接真实调用）
  src/bin/setup.rs     子命令契约（阶段 14 实现）
```

## 关键设计

### 路径守卫：白名单 + 拒绝 `..`

`PathGuard` 只认 `samples/`、`sessions/`、`renders/` 三棵树。两个入口：

- `resolve_existing`：输入必须已存在，`canonicalize` 后校验前缀。
- `resolve_output`：输出可不存在，但父目录必须存在且在白名单内。

**任何含 `..` 的路径一律 403**，不先判断目标是否存在。原因见下面踩坑 1。

### 算子白名单 21 个，`restore` 不在里面

`/op` 只收 21 个确定性算子；人脸修复走独立的 `POST /restore`，因为它有
自己的预置条件（gate 非 reject + identity 参照存在）与配额（1 次/会话）。
把它塞进 `/op` 会让"确定性算子"和"生成式算子"共享同一套校验，早晚出事。

### 配额五类

| 额度 | 上限 | 说明 |
|---|---|---|
| changes | 12 | 变更类总次数 |
| upscales | 1 | 超分 |
| geometry | 1 | crop / rotate，同时占 changes |
| restores | 1 | GPEN，同时占 changes |
| checks | 60 | 检查类免费但有天花板，防刷 |

几何算子执行时必须 `reset_geometry()`：清空 masks、crops、artifacts，指针归零。
否则会出现"mask 与图对不上"的静默错误——这种错误不报，只是结果诡异。

### meta.json 原子写

先写 `meta.json.tmp` 再 `rename`。断电只会丢掉最后一次，不会留下半个 JSON。

### 图片尺寸自己读文件头

Rust 只解析 PNG 的 IHDR 和 JPEG 的 SOF 段，拿宽高用来建会话。不依赖 worker，
也不把整张图读进内存（只读前 64KB）。

## 踩坑

### 1. `..` 逃逸的返回值不稳定

最初只有 `resolve_output` 检查父目录组件，`resolve_existing` 靠 `canonicalize`
兜底。测试里 `samples/../../etc/passwd` 在临时目录下解析到 `/tmp/etc/passwd`（不
存在），于是报 `not_found` 而不是 `path_not_allowed`。

结果虽然安全，但**行为取决于目标是否存在**，测试和调用方都没法依赖。改成
`absolute()` 里统一拒绝 `ParentDir`，两种入口行为一致，也不再泄露"某个路径是否存在"。

### 2. `Session` 需要 Debug

`store.get("bad-id").unwrap_err()` 要求 `Ok` 侧实现 `Debug`。给 `Session` 加
`#[derive(Debug)]` 即可。`Artifact` / `GateReport` 本来就满足了。

### 3. clap 的 `env` 需要 feature

`#[arg(env = "...")]` 在 clap 4 里要显式开 `env` feature，否则报 "method not found"。

## 验证

```bash
cargo build     # 0 warning
cargo test      # 35 passed（本阶段结束时）
```

冒烟（真起服务、真发请求）：

| 请求 | 期望 | 实际 |
|---|---|---|
| `GET /health` | 200，`state=ready`，`worker.state=absent` | ✅ |
| `POST /session`（真实 PNG） | 201，宽高正确 | ✅ 64×64 |
| `POST /session`（`../../../etc/passwd`） | 403 `path_not_allowed` | ✅ |
| `POST /session`（不存在文件） | 404 | ✅ |
| `POST /session/{id}/undo`（空栈） | 409 `conflict` | ✅ |
| `POST /upscale` | 501 `not_implemented` | ✅ |

未实现的端点返回 **501 而不是 404**：客户端能区分"路由写错了"和"还没做"。
