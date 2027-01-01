# 97 v32 extended timeout 调查与修复（2027-01-01）

接 94 号回传：current 100 force 0.950 / placed 0.960
（无条件放行线），extended 50 force/placed 0.740，
退化 21-22pp 超 15pp 红线；extended 13 个失败 =
真 timeout 11 + descend_contact 2，close_steps mean
131.46（current 67.04，2 倍）、max 389；失败相位
pregrasp 9 / descend 7 / done 5 / close 3 / select 2
（双臂计数）。决策：grasp 先开训（95 号），extended
修复并行（本文 + 98 号）。

## 1. 调查：timeout 烧在哪

- 时域账：grasp 780 = pregrasp 140 + descend 240 +
  close 380 + margin 20（skill_cfg 镜像）。一次失败
  尝试 select+pregrasp+descend+close 约 200-300 步，
  780 只装约 3 次尝试，attempts 预算 6 次用不完，
  失败只能读 timeout（84 号结论，50 局数据再次证实：
  timeout 11/50 而 expert_failed 仅 2/50）。
- close 是最大单相位：mean 131、max 389。代码核查
  发现 close 有一个无出口区：close-missed 中止只在
  fmin<0.8N 时触发（160/240 界）；加载角部
  0.8≤fmin<2.5N（低于 lift 阈值 2.5N）且未 reached
  时，没有任何早退，直到 t_phase>380 才判 close
  failed——一次 close 吃掉近半时域。extended 大
  rel_yaw 角部加载正是这个签名。
- contact creep 地板：v19 把接触段 ramp 地板压到
  0.0006/step（防尖峰），extended 尖峰率已降到
  0.02、spike_event 0，close 时间却翻倍——地板在
  大 rel 区可能过慢。v28 predict/corner/missed 三件
  在 20 局样本基本未触发（83 号），剩余 close 时间
  在 contact creep + backoff 循环 + 上述无出口区。
- fast-retry 连续上限 2（v29）：第 3 次失败回
  select 重扫（回观察位+pregrasp，约 100+ 步）。
  当时防的是目标估计陈旧；但 _refresh_target 在
  descend/close 每 tick 都跑，moved_abort 仍走
  select，陈旧风险已被覆盖，上限 2 偏保守。
- pregrasp 失败相位 9 是行锁受害者（84 号），根源
  臂在 descend/close 重试循环；治根源臂周期成本，
  不动行锁。时域不抬：抬 grasp 时域挤压串联 9000
  预算（4 盒最坏 6640）且掩盖周期成本。

## 2. 修复三件（独立消融，默认全开）

1. close stall 早退 `EPR_V32_CLOSE_STALL`：
   rel≥8°、t_phase>240、未 reached、fmin<2.5N →
   中止转 fast retry（close_ctrl.close_stall_abort）。
   小 rel（current 档）/已 reached/fmin≥2.5 不触发，
   current 路径不变。省下无出口区尾部约 140 步。
2. creep 地板抬升 `EPR_V32_CREEP_FLOOR`：contact 段
   rel≥8° 且 fmax≤f_hi 时 ramp 地板 0.0006→0.0012
   （回到 v17 地板）。fmax>f_hi、corner backoff、
   f_abort 档位全不变；小 rel 不变。
3. fast-retry 上限 2→4 `EPR_V32_FAST_RETRY4`：
   连续原地重试最多 4 次再回 select 重扫；
   attempts 总预算不变，over-force/moved 仍走 select。

成功判定/力保护档位零改动。diagnose 新增
`--no-v32-close-stall/--no-v32-creep-floor/
--no-v32-fast-retry4` 三开关 + ablation 字段。

## 3. 预期与风险

目标 extended force ≥0.80（退化回 15pp 内：
0.950−0.15），timeout 明显下降，current ≥0.90
不回归，尖峰率 ≤4%。风险：stall 早退砍掉
240-380 步间本可成功的慢 close（靠 fast retry
补回，98 号消融判定）；creep 提速尖峰回升
（fmax≤f_hi 门控 + 尖峰判定兜底）；fast-retry 4
次目标陈旧（refresh 每 tick + moved 走 select）。
全部合成自检，待本地按 98 号跑。
