# 72 v25 done 记 timeout 调查 + 修复（2027-01-01）

## 71 号回传判读

v24 消融 20 局/组：默认 force 0.800、timeout 4/20，未
明显少于关 stage1 组 4/20；尖峰全组 0（stage1 提速
安全）；关 align 组 0.850。疑点：默认/关 align/
horizon-v23 三组失败局 fail_expert_phase_hist 全含
done（各 4 次）——专家走到 done 终态仍记 timeout。

## 调查（先调查后修复）

1. **expert done ≠ 成功，是失败终态**。单臂进 done 的
   路径：attempts 耗尽（_recover）、no_target、
   descend_contact、close_failed（moved/close missed/
   fmin<2.5）、over_force、place_blocked，全部
   `failed=True + fail_reason`；非失败进 done 只有
   全部任务已放置。done 相位动作是 hold pose、夹爪
   张开（cmd 0），无任何出口——双臂都 done 后结局
   不可能再变。
2. **成功判定没坏**。grasp 技能成功 = 当前持有且
   cur_fmin ≥ 2.5N（cur_grasped）+ held，力口径再叠
   peak ≤ 18N；SkillEnv.step 在 placed 谓词成立时
   立即终止并回写 env.done。专家真抓到必然先触发
   谓词终止，走不到 done。所以 done 局不是"成功被
   记成 timeout"，是真失败被记成 timeout。**done
   绝不能算成功**：失败臂 done 时空手、夹爪张开，
   按 done 判成功就是假成功。
3. **缺的是专家终态早停**。环境只在全放置/crush/
   fell/时域终止；技能局循环（train_skills
   _skill_episode）没有专家终态检查——而
   clutter_expert 自带 runner 早就有
   `expert.phase=='done' and (failed or t_phase>25)`
   早停。结果：双臂失败 done 后空转到 780 步时域，
   fail 记 timeout，失败归因被污染（timeout 里混着
   close_failed/no_target 等真因），还白烧算力。
   fail_expert_phase_hist 数的是双臂相位条目，
   done 4 次 ≈ 失败局双臂多已终态，与此一致。
4. **align 容差 5mm 保留**。关 align 0.850 vs 默认
   0.800 是 20 局里 1 局之差，二项 SE≈0.089，差异
   在 1 SE 内，是噪声不是证据；5mm 在指垫跨骑余量
   （>30mm）内的机制论证不变。按小样本噪声回退
   参数是过拟合，100 局再判。

## 修复

- `skill_cfg.expert_terminal_fail(phases, fail_reasons,
  t_phase_max)` 纯函数：双臂 done + 有 fail_reason →
  `expert_failed:<reason+...>`；双臂 done 非失败且
  t_phase>25（放置保持窗）→ `expert_done_no_success`；
  单臂 done 另一臂在干活 → None 继续跑。
- train_skills 技能局循环：仅专家局（agent None 或
  policy_prob≤0；DAgger 局专家状态不随 policy 步
  推进，不适用）、且成功谓词未成立时，早停并把
  fail 记为上述标签；stat 新增 expert_fail_reasons。
- diagnose 新增 expert_fail_reason_hist；fail_classes
  自动把 expert_failed:* 与真 timeout 分开。
- 提交包 vendored skill_cfg 同步。
- 成功判定零改动，防假成功。

## 预期与风险（待 73 号验证）

- **force/placed 率不变**：早停只改失败标签和省
  步数，不改变任何局的结局。默认组仍是 0.80 水平，
  timeout 计数会降、expert_failed:* 出现——这正是
  要看的归因。不要把 timeout 下降误读成能力提升。
- 真 timeout（时域耗尽、专家未终态）剩多少、失败
  真因分布（close_failed/no_target/attempts 耗尽
  各几局）由 73 号回传决定下一步杠杆：若主要是
  attempts 耗尽，下一步是重试策略/attempts 上限与
  时域的配比，而不是继续调力控或接近速度。
- 全部合成自检（test_v25 17 项），未跑仿真。
