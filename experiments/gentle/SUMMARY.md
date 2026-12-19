# Gentle 风格阶段总结

状态：阶段性冻结。以后整体完善 StyleRUA 时再微调。所有代码改动都未提交。

## 1. 目标

- 风格定义：在物体完整、抓取稳定、放置成功的前提下，尽量减小夹持力和落放冲击。
- 对照：用原始 PyRUA（baseline）做 A/B 对比，任务为 libero_object、seed 0。
- 成功判定：StyleRUA 的所有判定都和 baseline 一致（latch）。任务谓词第一次满足时 episode 立即结束。

## 2. 实现

### PyRUA-Lean（本仓库）
| 文件 | 内容 |
|---|---|
| `src/pyrualean/style.py` | 风格注册与 `GENTLE_HEAD` 提示词（软抓取 -> 带余量运输 -> `place` 减速着陆 -> 处理被挡情况）；风格经验库（jsonl，`off/read/readwrite`） |
| `src/pyrualean/play.py` | `build_prompt(style_text=...)`；episode 结束后写入风格指标，并可写回经验库 |
| `src/pyrualean/cli.py` | `--style`、`--style-memory`、`--style-memory-path` |
| `src/pyrualean/libero.py` | 抓取力与支撑力遥测，用于 gripPeak、hold、impact 统计 |
| `tests/test_style.py` | 风格与提示词测试，包括 `test_gentle_uses_the_baseline_success_rule` |

### RPent（`/workdata/rpent/RPent/robots/libero/`，未提交）
- `force_grip.py::_clearance`：用 `mj_geomDistance` 计算物体和手各自到下方障碍的净空。这个距离与碰撞凸包一致；`mj_ray` 打的是网格三角面，与碰撞不一致，不能用。
- 通过 `env_server` / `env_client` 暴露 `env.place_clearance`。
- `tools.py::place(...)`：
  - 参数：`fast_mm=4, slow_zone_m=0.02, seek_m=0.03, hover_m=0.003`。
  - 两段速度：先快速下降，在最后 `slow_zone_m` 内线性减速到 `speed`。由于 OSC 滞后约 4 mm，减速区要提前至少 4 mm 结束。
  - 手先于物体触碰时（`hand_first`）：停在障碍上方 `hover_m`，返回 `blocked=True` 和 `blocked_by`，不去碰它。
  - 同时返回 `stopped_short`、`drop_if_released_m`。

## 3. A/B 结果（gentle t0/t1）

注意：gentle_t0/t1 是在旧的 final 判定（结束时判定）下跑的，之后已改回 latch，所以下表只是定性参考。

```
              succ  impact(N)  src       gripPeak(N)  hold(N)  steps  turns  prompt tok
baseline_t0   yes   4.77       pi0_pick  21.7         18.8     281    4-5    ~55-80k
gentle_t0     yes   4.65       release   2.58         1.8      2992   ~20    ~790k
baseline_t1   yes   0 (*)      -         152.8        20.0     207    4-5
gentle_t1     yes   3.21       release   1.83         1.5      2003   21     911k (834k cached)
```
(*) baseline_t1 在篮子上方约 17 cm 处 `release()`。物体还在下落时，第 7 步谓词就满足、episode 结束，所以 impact 没有测到。这是判定方式造成的假象。

结论：
- 夹持力下降约一个数量级（gripPeak 21.7/152.8 N -> 2.6/1.8 N），这一项有效。
- 落放冲击下降有限（4.77 -> 4.65 N；t1 为 3.21 N）。主要原因是篮子接触非常硬，见第 4 节。
- 代价是步数约 10 倍，turns 和 token 也约 10 倍。主要消耗在 `place` 反复被挡之后的重抓和 `move_to`。

运行与统计：`experiments/gentle/ab_run.sh <baseline|gentle> <gpu> <tasks...>`、`experiments/gentle/ab_impact.py`；数据在 `runs/ab/`，旧版本在 `runs/ab/_old_v1/`。

## 4. 关键发现

- 接触刚度：LIBERO 扫描类物体（basket、salad_dressing 等）的接触参数是 `solref="0.001 1" solimp="0.998 0.998 0.001"`，非常硬。即使以 0.18 mm/步接近，也会出现单个子步的尖峰（约 5 N）；1~2 cm 的落差就有 4~5 N。桌面接触软得多（约 0.7~1.3 N）。
- 几何：Panda 手比篮子内宽更宽。物体被水平夹着时悬得偏高，手会先落到篮沿上，`place` 返回 `blocked_by=basket_1`。
  - gentle_t0：被挡 5 次，`drop_if_released` 为 1.4~3.0 cm，重抓只能多下降约 1.5 cm。
  - gentle_t1：被挡 4 次。
- 腕部旋转 90° 不可靠：末端执行器会横向偏移，物体净空反而为 0。
- `release()` 偏硬：gentle_t1 在 `place(release=False)` 接触时只有 0.65 N，随后单独调用 `release()` 却达到 3.21 N；`place` 自带的松手在桌面上只有 0.135 N。推测原因是硬接触上手指张开太快，尚未验证。
- 判定方式会影响指标：在 latch 下，高处松手可能在物体落地前就判成功，冲击测不到。比较 impact 时要注意这一点。

## 5. 待办（整体完善时再做）

1. `release()`：先卸力，再慢慢张开。
2. 提示词：优先用 `place` 自带的松手，不单独调用 `release()`。
3. 被挡且落差 < 约 2 cm 时，直接慢慢松手，不再重抓，以减少步数和 token。
4. 抓取姿态和夹持高度：让物体在手下方伸出更多，从根本上避免手被篮沿挡住。
5. 在 latch 判定下重跑 gentle t0~t4，与 `baseline_t0..t4` 对比。
6. impact 的测量窗口：决定在 latch 结束后是否补测若干步的着陆冲击（只用于统计，不影响判定），以修正 baseline_t1 这类假象。

## 6. 运维备忘

- 环境：`source /workdata/rpent/env.sh`。baseline 用 `PYTHONPATH=/workdata/PyRUA-Lean-base/src`（HEAD 的 git worktree）。
- 杀进程时连同 `env_server` 一起杀。否则孤儿 server 会继续占着端口，下一次运行会悄悄连到它。
- `experiments/gentle/diag_*.py`、`smoke_*.py` 是诊断脚本。其中部分设置了 `env.defer_success = True`，只用于诊断，与正式判定无关。
