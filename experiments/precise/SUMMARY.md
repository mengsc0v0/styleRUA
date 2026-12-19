# Precise 风格总结报告（与 PyRUA-Lean 原版对比）

状态：第一版完成，待完整重跑与微调。所有代码改动都未提交。

## 1. 目标与对比设置

- 风格定义：在任务成功、物体不掉不倒的前提下，让每个被放置的物体落在目标中心
  （水平误差目标 < 5 mm），并保持正立（`tilt` 小）。步数、turns、token 排在其后。
- 对照组 baseline = **PyRUA-Lean 原版**（git HEAD 的 worktree，`PYTHONPATH=/workdata/PyRUA-Lean-base/src`），
  不加任何风格。实验组 precise = 本仓库 + `--style precise`。
- 两组设置完全相同：gpt-6.2-sol（aihubmix），seed 0，`--arm cells`，`--max-turns 40`，
  `--budget-s 7200`，相同 GPU 环境与 RPent。
- 成功判定两组一致（latch：任务谓词第一次满足即结束）。因此必须在触地前对准，
  触地后无法再修正。
- 误差由实验侧用仿真真值离线计算（`experiments/precise/ab_place.py`），不参与判定：
  物体中心到目标区域中心的水平距离；多物体放进同一容器时取物体组质心。
  `tilt` 为相对初始静置姿态的倾斜（与绕 z 的转动无关）。

## 2. precise 在 PyRUA-Lean 之上增加了什么

| 环节 | PyRUA-Lean 原版 | precise |
|---|---|---|
| 目标位置 | `segment().world_xyz`（表面点中值，偏向相机 1–3 cm） | `segment().center_xyz`（掩码顶部 1 cm 的中点）+ 腕部相机复测；容器用 `region_center` 交叉验证；抽屉取内壁间底面中心 |
| 抓取 | `pi0_pick`，VLA 常直接把物体拖到目标，落点由 VLA 决定 | `pi0_pick(stop_when_held=True)`：夹住离地即交还控制权 |
| 手中位姿 | 不感知 | `grip_state().in_hand_m`（物体中心相对末端）、`tilt_deg`；倾斜 > 8° 必须重抓 |
| 对准 | 一次 `move_to` | 瞄准点 = 目标中心 − `in_hand_m` + 经验修正；小步修正到 2 mm 内；搬运中受力/倾斜上升则先抬高 |
| 放置前检查 | 无 | `place(preview=True)`：不动手臂，预测能否放平（`landing_stable`、质心余量）与手指是否先碰（`hand_first`） |
| 下放 | `pi0_*` 或 `move_to` + `release`，常在高处松手 | `place(seek_m=0.0, guard_tip=True)`：竖直下降保持 x/y，接近时减速，预测不稳则拒绝 |
| 多物体 | 无规划 | 关于容器中心对称的槽位，第二个放到第一个实际落点的镜像位置 |
| 经验 | 无 | 经验库按 (物体, 目标) 记录最终误差，下次给出修正量 |

### 代码位置
- PyRUA-Lean：`src/pyrualean/style.py`（`PRECISE_HEAD`、经验库 `placement_errors` / `aggregate_precise`），
  `src/pyrualean/libero.py`（`center_xyz`、`grip_state`、`pi0_pick(stop_when_held)`、
  `place(seek_m, guard_tip, preview)` 与 `Place` 的 `tip_risk` / `landing_stable` / `com_margin_mm` /
  `max_gap_mm` / `support_on` / `hand_first` / `object_drop_m`），`tests/test_libero.py`、`tests/test_style.py`。
- RPent（`/workdata/rpent/RPent/robots/libero/`）：
  - `force_grip.py`：`_ground_truth`；`in_hand_m` / `tilt_deg`；`_landing`（物体底面四角向下
    `mj_ray`，只看碰撞组 0；第一触点是承载角且质心在承载角凸包内 > 2 mm 才算稳定）；
    `_hull_margin`；`_clearance` 的每个候选都带 `landing`。
  - `tools.py::place`：`guard_tip`（不稳则 `tip_risk`、0 步；`seek` 时只选稳定点）、
    `preview`（只预测、0 步）。
- 实验脚本：`experiments/precise/ab_place.py`（误差分解）、`ab_table.py`（成对对比表）、
  `diag_landing.py`（着陆预测离线诊断）。

## 3. 与 PyRUA-Lean 原版的对比结果

数据：`runs/ab_spatial`、`runs/ab_goal`、`runs/ab_object`、`runs/ab_10`，
本轮重跑在 `runs/precise_v2`（覆盖 l10 precise t1/t3 与 baseline t3）。
统计：`python experiments/precise/ab_table.py runs/ab_spatial runs/ab_goal runs/ab_object runs/ab_10 runs/precise_v2`。

### 3.1 总体（21 对，两组都成功；已剔除 API 故障）

```
指标                   PyRUA-Lean   precise    变化
成功率                 21/21        21/21      持平
放置误差 中位数 (mm)    10.9         2.3       -79%
放置误差 均值   (mm)    13.6         3.9       -71%
误差 < 5 mm            4/21         17/21
误差 < 10 mm           10/21        19/21
precise 更准的对数      -            18/21      (另 3 对持平或差 < 1 mm)
倾斜 中位数 (deg)        4.1          1.7
倾斜 均值   (deg)        5.3          2.5
env 步数 中位数          249          482       ~1.9x
tool turns 中位数        5            8         ~1.6x
策略耗时 中位数 (min)    2.5          4.2       ~1.7x
token 中位数 (k)         89           191       ~2.2x
```

### 3.2 分 suite（误差与步数、token 取中位数）

```
suite           对数  误差 baseline -> precise (mm)   <5mm           步数            token(k)
libero_spatial   5    14.5 -> 4.4                     0/5 -> 4/5     148 -> 407      95 -> 205
libero_goal      5     9.9 -> 1.8                     2/5 -> 5/5     243 -> 551     138 -> 283
libero_object    7     9.1 -> 1.3                     2/7 -> 7/7     239 -> 465      62 -> 166
libero_10        4    17.3 -> 5.6                     1/4 -> 2/4     519 -> 1146    142 -> 616
```

### 3.3 逐对明细

```
suite   t  物体 -> 目标                    误差 mm B / P    tilt B / P    步数 B / P     token(k) B / P
spatial 0  bowl -> plate                   23.2 / 4.4       6.0 / 7.1      91 / 407       35 / 170
spatial 1  bowl -> plate                   14.5 / 5.1      14.4 / 1.9     257 / 476       95 / 377
spatial 2  bowl -> plate                    9.3 / 2.5       4.8 / 1.7     148 / 386      101 / 205
spatial 3  bowl -> plate                   27.0 / 10.3     12.1 / 1.4     106 / 169       39 / 65
spatial 4  bowl -> plate                   10.9 / 2.8      11.9 / 8.7     805 / 610      740 / 355
goal    1  bowl -> stove                    5.0 / 1.8       3.7 / 7.0     182 / 422       94 / 261
goal    2  wine bottle -> cabinet top       9.9 / 2.3       4.1 / 1.4     505 / 645      181 / 333
goal    3  bowl -> cabinet drawer top      22.4 / 2.0       4.3 / 2.2     614 / 2019     266 / 1132
goal    4  bowl -> cabinet top             19.6 / 1.0       1.4 / 1.7     243 / 551      138 / 283
goal    6  cream cheese -> bowl             0.5 / 0.5       1.9 / 1.1     141 / 355       64 / 149
object  0  alphabet soup -> basket          8.9 / 1.4       6.2 / 3.3     234 / 503       71 / 124
object  1  cream cheese -> basket           9.9 / 0.7       1.5 / 1.8     217 / 426       51 / 189
object  2  salad dressing -> basket         4.8 / 1.0       6.3 / 1.4     292 / 445       70 / 148
object  3  bbq sauce -> basket             14.5 / 1.0       2.2 / 0.6     249 / 500       62 / 165
object  4  ketchup -> basket                9.1 / 1.3       0.8 / 1.4     300 / 529       71 / 191
object  5  tomato sauce -> basket          32.2 / 2.6       5.3 / 1.3     239 / 465       54 / 187
object  6  butter -> basket                 3.2 / 2.0       1.5 / 1.7     226 / 426       51 / 166
l10     0  soup + tomato sauce -> basket   14.3 / 3.7      20.0 / 4.7     508 / 1169     146 / 403
l10     1  cream cheese + butter -> basket 20.3 / 7.2       2.5 / 0.6     497 / 1989      89 / 1214
l10     2  moka pot -> stove                3.7 / 3.9       0.4 / 1.3     530 / 482      138 / 139
l10     3  bowl -> bottom drawer (关上)    23.0 / 23.4      0.0 / 0.0    1048 / 1122     525 / 828
```
B = PyRUA-Lean 原版，P = precise。l10 两物体任务的误差为物体组质心误差，tilt 取两物体中较大者。

未计入成对统计（均为 API 故障：余额耗尽、SSL、超时，非策略失败）：
goal precise t8/t9；l10 precise t4；l10 baseline t4/t6/t7。l10 baseline t5 没有对应的 precise 运行。

### 3.4 结论
- 精度：误差中位数 10.9 -> 2.3 mm，< 5 mm 的比例 19% -> 81%，21 对中 18 对更准，
  其余 3 对持平（goal t6 都是 0.5 mm、l10 t2 3.7/3.9 mm、l10 t3 23.0/23.4 mm）。
  提升在单物体放盘/放篮/放灶台上最明显（object 全部 < 3 mm）。
- 姿态：倾斜中位数 4.1° -> 1.7°，均值 5.3° -> 2.5°；本轮改进后 l10 t1 的奶酪盒不再翻倒
  （上一版 58.5° -> 0.6°）。
- 成功率：不下降（21/21 对 21/21）。
- 代价：步数约 1.9 倍、turns 约 1.6 倍、耗时约 1.7 倍、token 约 2.2 倍。
  长任务（l10）开销更大：l10 t1 用了 23 turns、约 30 min、1.2 M token。

## 4. 本轮改进与重跑（l10 t1、t3）

改进（相对上一版 precise）：着陆稳定性预测 + `place(guard_tip)`、`place(preview)`、
提示词（倾斜硬规则、扁平物体抓高、蹭碰检测、抽屉中心、翻倒后先扶正）。

```
                      上一版 precise           本轮 precise             PyRUA-Lean
l10 t1 误差 / tilt     16.0 mm / 58.5°(翻倒)   7.2 mm / 0.6°            20.3 mm / 2.5°
l10 t1 成本            15 turns, 559k tok      23 turns, 1214k tok      5 turns, 89k tok
l10 t3 误差            26.3 mm                 23.4 mm                  23.0 mm
```
- t1：`preview` 9 次，全部预测能放平（质心余量约 +21 mm），但全部 `hand_first`（手指先碰篮沿）；
  `place` 5 次中 4 次 `blocked_by=basket_1`。最后靠转腕、换抓取位置才放下。
  稳定性预测解决了翻倒，但"手先碰篮沿"消耗了大量 turns。
- t3：两组误差都约 23 mm（y 方向 −23 mm），而且 precise 放下时在抽屉中心上方，
  误差主要来自关抽屉过程。`preview` 曾正确报出 `tip_risk`（抽屉区域中心一部分在柜体下方）。

## 5. 关键发现

- **VLA 自行完成**是原版误差的主要来源之一：`pi0_pick` 认识这些任务，会把物体直接拖到目标，
  触地即判成功。`stop_when_held=True` 交还控制权后才能精确对准。
- **分割中心偏差**：`world_xyz` 偏向相机 1–3 cm；`center_xyz` 把对准误差降到几 mm。
- **手中偏移**：碗抓沿时物体中心距指尖 3–5 cm，扁平盒在 l10 t1 中偏 3 cm，必须用 `in_hand_m` 补偿，
  搬运后还要复读。
- **倾斜度量必须与偏航无关**，否则物体绕 z 转动会被误判为倾斜而反复重抓。
- **共享容器**：两个物体放进同一个篮子，按组质心评分，需要对称槽位。
- **篮沿**：Panda 手比篮子内宽更宽，扁平物体被夹在中部时手指先碰篮沿（与 gentle 的发现一致）；
  稳定性预测能避免翻倒，但绕不开篮沿。
- **抽屉**：放置后还要关抽屉，关闭过程会改变碗相对抽屉的位置，两组误差同为约 23 mm。
- **经验库**：precise 运行使用共享经验库（readwrite），后面的任务能读到前面任务的修正量；
  这是 precise 的设计的一部分，但对比时要注意它不是"冷启动"。

## 6. 局限与待办

1. 样本：每个任务只有 seed 0、单次运行，21 对；需要多 seed 重跑确认方差。
2. 补跑 API 故障的任务：goal t8/t9（precise）、l10 t4（两组）、l10 t5（precise）、l10 t6/t7（baseline）。
3. 篮沿：`place` 被挡且预测能放稳、落差 < 约 3 cm 时就地慢慢松手，减少 l10 篮子任务的 turns。
4. 抽屉：分析关抽屉时碗的位移（贴着后壁/前壁），决定放置时是否预留偏移。
5. 成本：长任务减少重复感知（每次放置只做一次腕部复测），`preview` 只在必要时调用。
6. 统计口径：`tilt` 为放置物体的最大倾斜；必要时补充"最终是否正立"的二值指标。

## 7. 运维备忘

- 环境：`source /workdata/rpent/env.sh`（提供 `python` 与 `AIHUBMIX_API_KEY`）。
- 运行：`SUITE=<suite> OUT=<dir> setsid nohup bash experiments/gentle/ab_run.sh <baseline|precise> <gpu> <tasks...> < /dev/null &`。
- 杀进程时连同 `env_server` 一起杀，否则孤儿 server 占着端口。
- 批量跑之前先用极小请求测一下 API（余额、连通性）。
