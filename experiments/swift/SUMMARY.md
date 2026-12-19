# Swift 风格总结报告（与 PyRUA-Lean 原版对比）

状态：第一版完成。所有代码改动都未提交（PyRUA-Lean 工作区 + RPent `gentle-style` 分支）。

## 1. 目标与对比设置

- 风格定义：在保证成功率和必要物理约束（不掉、不砸）的前提下，尽可能缩短完成时间。
  原则：能快则快、边走边看、异常才停。
- baseline = PyRUA-Lean 原版（`PYTHONPATH=/workdata/PyRUA-Lean-base/src`，无风格）；
  swift = 本仓库 + `--style swift --style-memory readwrite`。
- 设置相同：gpt-6.2-sol（aihubmix），seed 0，`--arm cells`，`--max-turns 40`，`--budget-s 7200`。
- 运行：`SUITE=... OUT=... bash experiments/gentle/ab_run.sh swift <gpu> <tasks>`；
  表格：`python experiments/swift/ab_speed.py runs/ab_object runs/ab_swift ...`。

## 2. 关键观察：时间花在哪里

原版一个回合 ~110–250 s，其中仿真运动只有 ~13 s；大头是 LLM 往返（每轮 15–30 s）
和每轮之间机器人静止等待。所以 swift 同时做两件事：
1. 少轮次：整个 抓-搬-放 写进一次 python 调用，用 if 检查代替看图/打印，失败才停下。
2. 快运动：空手 `step_clip=0.05` + `via` 直接过路点；手持搬运按经验库给的速度，
   运动中 `watch` 监测打滑，异常局部处理（降速/重抓），不额外调用 LLM。

## 3. swift 在 PyRUA-Lean 之上增加了什么

| 环节 | 原版 | swift |
|---|---|---|
| 空手移动 | 默认 step_clip 0.025 左右，多段 move_to | 0.05 + `via`，一次调用 |
| 搬运 | 无监测，速度保守 | `move_to(step_clip=S, via=[lift], watch=True)`：打滑 > 2 mm 自动减半速度、加力 1.5×；掉落立即停 |
| 检查 | 每步看图 / 打印 / 新一轮 LLM | 调用内 if 检查（`p.success`、开口 0.01–0.05、`m.watch["lost"]`） |
| 放置 | 各自为政 | `place(fast_mm=10, speed_mm=1.5, slow_zone_m=0.015)`，被挡且落差 < 3 cm 直接 release |
| 经验 | 无 | 按物体类别记录搬运速度、打滑、步数、放置冲击；建议"最快且没出事"的速度 |

闭环：`watch` 的结果（ok / slowed / lost）写入经验库 → 下次同类物体的建议速度：
- 没失败过：0.05（上限）；
- 有失败：失败速度以下最快的成功速度，否则失败速度 × 0.6。
- 判定：`lost`；`slowed` = 打滑 > 5 mm 或降速 ≥ 2 次（1 次轻微沉降仍算 ok）。
- 只统计 `watch=True` 的手持移动（拉抽屉、推物体不算搬运）；`place(preview=True)` 不计。

### 代码位置
- PyRUA-Lean `src/pyrualean/style.py`：`SWIFT_HEAD`、`speed_rows`、`aggregate_swift`、`_render_swift`、`MAX_CLIP`。
- `src/pyrualean/libero.py`：`move_to(via, accel_mm, watch, lift_clip, slip_mm)`；`_summary` 的 `motion`（moved_mm / peak_mm / still_steps）。
- `src/pyrualean/play.py`：`_file_style` 的 swift 分支；`cli.py` 帮助文本。
- RPent `robots/libero/tools.py`：`move_to` 的 via / accel / watch（返回 `watch` 与 `peak_step_mm`）；`force_grip.py` 的 `track` / `step_mm`。
- 测试：`tests/test_libero.py`、`tests/test_style.py`（全量 338 passed, 2 skipped）。
- 实验：`experiments/swift/calib_speed.py`（标定）、`experiments/swift/ab_speed.py`（对比表）。

## 4. 标定（脚本，无 LLM，`runs/swift_calib/`）

| 物体 | 夹持 | 结果 |
|---|---|---|
| soup / salad_dressing / ketchup / milk / OJ | 默认、1 N、3 N、10 N | v50：抬升 16–17 步、搬运 22 步（原速 50–54 / 80 步），打滑 ≤ 1.6 mm |
| ketchup | 3 N + 原速 | 4 次降速后仍掉落（打滑 45.8 mm）——验证了 watch 在真实仿真里能触发 |

- OSC 实际只跟踪约 26% 的 step_clip（0.05 ≈ 13 mm/步）。
- 加 `accel_mm`（v50a8）反而比直接 v50 慢，提示里不推荐。

## 5. A/B 结果（19 对任务，seed 0）

成功率：baseline 19/19，swift 19/19。

| 指标 | baseline 均值 | swift 均值 | baseline 中位 | swift 中位 |
|---|---|---|---|---|
| 端到端 wall s | 182.5 | **69.6** | 128.7 | **65.9** |
| 仿真运动 sim s | 13.5 | 9.6 | 11.7 | 8.1 |
| 原语耗时 move s | 31.0 | 25.2 | 27.7 | 22.2 |
| 停顿 pause s | 99.5 | 14.2 | 44.4 | 13.1 |
| 停顿次数 | 2.8 | 0.8 | 2 | 1 |
| 搬运 step_clip (mm) | 13.5 | 35.4 | 12.2 | 38.8 |
| LLM 调用 | 6.1 | 2.8 | 5 | 3 |
| token k | 120.8 | 55.6 | 70.6 | 56.8 |
| 恢复次数 | 0.1 | 1.1 | 0 | 0 |

分套件（均值）：

| 套件 | 成功 b / s | wall b → s | sim | pause | LLM | recov s |
|---|---|---|---|---|---|---|
| object (t0–6) | 7/7 · 7/7 | 111 → 55 | 12.6 → 7.3 | 31 → 5 | 4.4 → 2.3 | 0.1 |
| spatial (t0–4) | 5/5 · 5/5 | 250 → 73 | 14.0 → 11.6 | 172 → 13 | 7.8 → 2.8 | 3.0 |
| goal (t1,2,3,4,6,8,9) | 7/7 · 7/7 | 205 → 82 | 14.1 → 10.4 | 116 → 25 | 6.6 → 3.4 | 0.7 |

- object 的典型 swift 回合：1 轮 python + finish。
- 闭环例子（akita_black_bowl）：第一次 0.05 搬运碗掉落（watch 发现、重抓完成）；
  之后的任务从经验库拿到 0.012–0.03 的建议，后续搬运基本无降速；罐头/瓶子类一直 0.05。
  recov 增加即来自这些局部修正，没有增加 LLM 调用。
- goal t9 首跑因 API 连续 8 次超时耗尽 2 h 预算（非风格问题），重跑于 `runs/ab_swift_goal_r` 成功（51 s vs 75 s）。

### 指标定义（`ab_speed.py`）
- wall：`policy_wall_s`；sim：env_steps × 0.05 s（20 Hz）；move：运动原语内的墙钟时间；
- pause / n_pause：两次有状态调用之间 > 1 s 的间隔（LLM 往返、感知）总和与次数；
- mm/st：手持搬运的 step_clip（mm）；llm：`generation.requests`；recov：额外抓取 + watch 降速/掉落。

## 6. 局限
- 只有 seed 0；baseline 用的是之前已有的运行，不是同时跑的。
- `pi0_pick` 后物体已离地，`lifted_at_step` = 0，`lift_clip` 不起作用（pi0 流程无影响）。
- libero_object 里 `place` 常在触地前就判定成功，放置冲击多数测不到（记为 None）。
- 速度只通过 step_clip 调；accel 实测更慢，未使用。
- 经验库在运行中持续写入（`runs/_style-memory/swift_ab.jsonl`），所以各任务看到的库不同，顺序会影响结果。

## 7. 扩展（例如 Cautious）
在 `style.py` 的 `STYLES` 加名字、`render_section` 加 `_render_*` 分发、`play.py::_file_style`
加一个分支写入自己的经验行即可；`watch`、`motion`、`place` 的统计字段可直接复用。
