# 99 v33 grasp 策略差调查与修复（2027-01-01）

回传（92 号）：grasp 最佳 round2 eval placed 0.70 /
force 0.60 / crush 0.05；DAgger 后 collect force
0.979→0.02–0.10，演示保留 47→1–5 局/轮；eval peakF
mean 77–1556N、p95 上万。串联 smoke 前 3 局 placed
1/4、0、0，peak 263N。本地最小修复 PPOActorCritic.act
critic_obs 维度 bug（value 返 0）。

## 调查结论

1. **peakF 极端值是真大力，不是口径错**（与 v31
   pre-roll 离群不同）：force 口径已排除 pre-roll。
   机制：策略位置动作饱和 = 15mm/步（ACT_POS）压入
   刚性接触，PD 单步可达 10^4N；force_shield/
   hard_clamp 是反应式（力出现后才冻结/阻尼），
   护盾在技能评估中生效但拦不住第一步穿透。
   env 的 rate_limit_action（shield 开时）有
   POS_RATE_STEP=0.6，但它限的是位置动作逐维
   每步的**变化率**（|a_t-a_{t-1}|≤0.6/维），
   不是动作**模长**上限：持续饱和输出约 2 步
   即爬满 15mm/步并保持，限不住稳态臂速
   （夹爪闭合变化率另限 0.06/步）。v33 的
   cap 0.5 是模长上限，与变化率限制是两回事。
   专家动作模长
   也可达 1，但 servo 近目标增益衰减，策略没有。
2. **DAgger 崩溃三因**：
   - success-only 过滤：策略弱时纠正数据（策略访问
     状态+专家标签）恰被整局丢弃，round1–3 只剩
     1–5 局新数据，BC 在 round0 数据上反复拟合。
   - policy_prob 0.4/0.6/0.8 逐歩随机混合 vs 有状态
     专家 FSM：policy 步专家 advance=False，相位/
     cmd 不推进，标签与实际状态错位，collect 崩。
   - obs norm 每轮在累积数据上重拟合，输入分布在
     已拟合 actor 下逐轮漂移。
3. **BC 本身弱**：round0 仅 47 局/7867 步演示，
   eval placed 0.15/force 0.000。grasp 精度要求
   远高于 lift_carry/place（后两者已训成），
   演示量与 epochs 都不够。
4. **PPO act bug**：skill_selector 不传 critic_obs，
   254 维 actor obs 喂 288 维 critic 崩。本地最小
   修复方向正确，正式并入并加维度守卫。

## 修复（默认全开，消融开关齐）

1. `cap_policy_action`：策略每臂位置动作模长 cap
   0.5（train collect/eval + selector 串联同 cap，
   `EPR_V33_POLICY_POS_CAP` / `--policy-pos-cap`，
   0/1=关）。旋转/夹爪不动。**BC 标签同 cap**
   （再验证问题 1）：专家标签位置模长可达 1，
   若只 cap 执行不 cap 标签，BC 学到的是饱和
   动作、靠执行 cap 事后缩放，训练/执行不一致；
   `ep_act` 标签与策略执行共用同一 `pos_cap`
   变量同值 cap（专家自身执行动作不 cap，
   演示轨迹不变）。
2. DAgger keep-all：round>0 保留全部可用局作纠正
   数据（`--no-dagger-keep-all` 回 v32）；round0
   仍 success-only（peak≤18 过滤不变）。
3. policy_prob  schedule 0/0.2/0.35/0.5 封顶
   （`--policy-prob-max`）。
4. obs norm round0 后冻结。
5. `--round0-mult`：round0 演示倍增（配方用 4，
   即 192 局）。
6. PPO act：critic_obs 缺失/维度不匹配 value=0，
   训练路径传匹配 critic_obs 不受影响。
7. vendored skill_cfg/skill_selector 同步。
   注：skill_selector 的 ImportError fallback 里
   cap_policy_action 只是恒等 clip、**没有 0.5
   模长 cap**（已在代码中标注 DEGRADED）；正常
   路径 import skill_cfg 的真 cap，fallback 路径
   不得用于串联评估/提交。

成功判定/专家行为/护盾零改动。lift_carry/place
旧 ckpt 不受影响（cap 作用策略执行动作与新训
BC 标签，串联时
三技能同 cap；lift/place eval 1.0 的动作模长
分布未测，100 号串联判定兜底，异常可关 cap 对照）。

## 未验证

合成自检 only。cap 0.5 是否拖慢 approach 致
timeout、keep-all 纠正标签质量、192 局演示+
160 epochs 能否把 BC force 拉过 0.5，待本地
按 100 号复训判定。
