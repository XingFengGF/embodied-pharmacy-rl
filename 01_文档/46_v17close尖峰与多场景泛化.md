# 46 v17 close 尖峰预防与多场景泛化（2026-12-31）

## 数据与诊断（v16 回传，grasp 门槛 B 100 局）

placed 0.96 / force 0.76；24/100 峰值 >18N；峰值相位 close 76 /
descend 24；峰值力 p95 59N。v16 修复有效（placed 回到 0.96），
剩下的是 close 尖峰本身。用户选定：继续修 close 尖峰 + 多场景
泛化。

静态核实（clutter_expert close 段 + pharmacy_clutter.json 力
参数）：F_target=[5,8]N，box F_safe=10N、F_crush=18N。v16 close
每步**先增 cmd 再查力**：ramp 0.015×yaw 缩放（下限 0.35）；角部
接触（fmax>f_hi=8N 且 fmin<0.35fmax）回退 0.03；fmax>f_safe 回退
0.04；f_abort=min(0.85×18, 1.25×10)=12.5N 整次重试。p95 59N
说明力在一两步内跳过 8/10/12.5 全部阈值——反应式回退结构上
太晚，必须接触前预防：降接触段 cmd 速度、提前介入阈值、
力上升率冻结。

## 1. close 力控曲线重构（scripts/close_ctrl.py，纯函数）

`close_ramp(f0, f1, rel_yaw, side_lying, prev_fmax, f_hi, f_safe)`
返回本步 ramp/backoff/freeze/reason，专家只负责应用与计数。
消融开关 `EPR_CLOSE_V17` 默认开，关时走原 v16 路径（代码原样
保留）；diagnose `--no-close-v17` 转发。

- **无接触段**（fmax≤2N；|rel_yaw|≥10° 预测角部接触时提前到
  fmax≤1N）：ramp 与 v12–v16 完全一致（0.015/侧躺 0.008，
  yaw 缩放下限 0.35）。
- **接触段**（任一指过接触阈值）：ramp 按力不对称度
  (fmax−fmin)/fmax、力差、|rel_yaw| 缩放：
  `scale=(1−0.85·asym)·(1−0.5·min(|yaw|/0.30,1))/(1+diff/8)`，
  下限 creep 0.0012/步防停滞。单指受载时 ramp 降到 v16 的
  1/4 以下，给盒子转入捏取、自由指到达留步数。
- **角部提前介入**：fmax>5N 且 fmin<0.35fmax（v12 等 fmax>8N）
  冻结 ramp + 小回退 0.01；fmax>f_hi 回退 0.03（v12 不变）；
  fmax>f_safe 回退 0.04。5N 介入距 18N 压溃线 13N 余量，且
  介入时 cmd 速度已被接触段压低。
- **力上升率冻结**：接触段 dfmax/dt>3N/步冻结 ramp 一步
  （不回退：均衡快速上升是捏取落座，只是不再喂 ramp）。
- 保留：f_abort=12.5N 整次重试、reached/hold、close-missed
  （55/160 步）逻辑全不变；力改为 ramp 决策前读取。
  平衡超 f_safe 时不再先加 ramp 再净回退（v16 净 −0.025，
  v17 −0.04）。

**门槛 A 不回归论证**：门槛 A yaw≈0、无随机化。无接触段 ramp
逐字相同；双指同载捏取 asym≈0、diff≈0、yaw 因子=1，接触段
scale=1，ramp=0.015 不变（test_v17 断言 6N/6N、8N/8N 均
0.015）。角部介入需 fmin<0.35fmax，同载路径不触发。唯一
可能影响门槛 A 的是 df 冻结：若正常捏取力上升 >3N/步会多
冻结几步（只延迟 reached，不改力窗口）。47 号第 1 步含门槛
A 20 局验证此点；若 close 步数明显变长，回传
close_df_freezes_mean 再调阈值，不要自行改。

风险（未验证）：creep 太慢可能把角部接触拖过 close-missed
160 步变重试（看 fail 相位 close/select 与
close_corner_freezes_mean）；角部回退 0.01/步连续触发可能
振荡开爪。两者都由 47 号 20 局消融先行暴露。

## 2. 多场景泛化分档（skill_cfg.SCENE_TIERS）

| 档 | yaw_range | tilt_range | pos_xy_m（均匀 ±，叠加 start_noise） |
|---|---|---|---|
| current | 0.30 | 0.10 | 0 |
| extended | 0.45 | 0.15 | 0.015 |
| stress | 0.60 | 0.20 | 0.030 |

`apply_scene_tier(spec, tier)`：current 返回 spec 原样（lift/
place 保持 0.20/0.05 窄基线，分档表按 grasp 单元写）；
extended/stress 覆盖 yaw/tilt/pos_xy。`SkillEnv(scene_tier=...)`
默认 current；`_randomize_poses` 的 xy 扰动仅 pos_xy_m>0 时抽
随机数，current 档 RNG 序列与 v16 逐字一致，扰动后仍按箱内
边界 clip。diagnose `--tier {current,extended,stress}` 默认
current，报告 json 记录 tier。注：门槛 A randomize_scale=0，
tier 对 A 无效，分档只测门槛 B。

stress 是超规格探针：失败是信息不是门槛。extended 才是
"决赛场景漂移"量级，放行判定仍看 current 门槛 B（47 号）。

## 3. diagnose 汇总新字段

43 号要求回传护栏触发次数与 directed_off 幅值分布，旧 gate
json 答不了。专家新增计数（episode 级，train_skills stat
以基线差分计入，pre-roll 失败局报累计值）：

- `guard_trigger_count`：descend 护栏触发 {mean,max,total}
- `directed_off_mm`：已应用定向偏移幅值池化 {count,mean,max,
  full_8mm_frac}（打满 8mm 比例，验 v16 限幅是否仍常态饱和）
- `close_corner_freezes_mean` / `close_df_freezes_mean`：
  v17 介入步数均值（消融归因：曲线到底有没有在干活）

旧 stat 无字段时 summarize 默认 0（test_v17 覆盖）。

## 4. 专家硬编码清单（只清单，不重构）

grep clutter_expert.py 尺寸/位置/阈值常数。决赛换机器人
（Galbot G1 / Fourier GR-3）或换药品尺寸时逐项核对；标
【几何】的与当前夹爪/箱体/药品尺寸绑定，【力】的与 18N
口径绑定，【时序】的与 50Hz 步长绑定。

| 常数 | 位置（约） | 绑定 |
|---|---|---|
| 手 yaw 钳 ±8° | _setup_grasp/_refresh_target | 【几何】指节扫箱壁 reach 0.098m@17° |
| reach=0.0887±0.033·sin(yaw)+0.002 | _refresh_grasp | 【几何】开爪手包络 AABB 实测 |
| 盲表偏移 [0,±8,±16]mm | _refresh_grasp | 【几何】指节横向余量 ~9mm |
| pregrasp 后退 0.09m、抬 0.035m | _refresh_grasp | 【几何】接近走廊 |
| 侧躺 z+=0.006、瓶 z+=0.032 | _refresh_grasp | 【几何】25mm 盒高/瓶身 0.10m/箱壁高 |
| 走廊 r2x/r2y=0.05/0.035（瓶 0.02） | _candidate | 【几何】药品半宽 + 夹爪扫掠 0.165×0.20m |
| psi 可行窗 [−55°,32°]、conf 0.35/0.6 | _candidate | 【几何/感知】 |
| up_z<0.80 拒选、up_z<0.30 侧躺判定 | _candidate/多处 | 【几何】姿态分类 |
| descend 护栏 6N/0.35/12N×3 步 | descend | 【力】 |
| close ramp 0.015/0.008、yaw 下限 0.35 | close_ctrl | 【力/时序】 |
| 角部 5N/0.35、回退 0.01/0.03/0.04、df 3N/步 | close_ctrl | 【力/时序】v17 新增 |
| f_abort=min(0.85·crush,1.25·safe) | close | 【力】 |
| reached fmin≥0.8f_hi 或 (≥f_lo 且 cmd≥0.85)；fmin≥2.5 判定捏住 | close | 【力】cmd 0.85 与盒宽绑定 |
| cmd_hold 上限 0.85、补力 0.012/步、0.62/0.80·f_safe | _hold_cmd 段 | 【力/几何】瓶 cmd~0.78–0.80 |
| hover +0.030/top+0.040、descend pos_step 0.10/0.16 | descend | 【几何/时序】 |
| lift +0.10m、air 点 bin 相对偏移 0.15/0.10/0.21 | close→lift | 【几何】箱体布局 |
| 相位超时表（close 380、missed 55/160 等） | 全机 + skill_cfg 镜像 | 【时序】50Hz |
| drop/slip 判定 fmin<0.8/1.5N | lift/air | 【力】 |

已参数化不在清单内：F_tgt/F_safe/F_crush（场景 json）、
pinch_ahead/grasp_z_off/force_scale（robot_profile）、
max_attempts（expert_cfg）、箱体边界/槽位（env 布局）。

## 自检与未验证

test_v17 新增 44 项（曲线单调性/阈值/门槛 A 等价/分档/
diagnose 字段/接线）。本机无 motrixsim：20 个可跑测试文件
全过（合计 635 项断言量级），5 个需 motrixsim 的跳过
（exploration_regression/rl_env/robot_grasp/robot_interaction/
robot_sensors）。vendored skill_cfg 已同步（test_v10_iii）。
全部合成自检，无仿真闭环：close 曲线是否真降尖峰、df 阈值
是否误伤正常捏取、extended 档退化幅度，待 47 号顺序验证。
