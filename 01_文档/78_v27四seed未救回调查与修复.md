# 78 v27 四 seed 未救回调查 + 修复（2027-01-01）

## 77 号回传判读

v26 默认 force 0.800，四 seed 结局全未变；关
task-skip 组 0.85，task-skip 开启使 700000
成功变 timeout；700013/700018 盲表钳制下仍
descend_contact；hover-raise 未触发。尖峰仍 0。

## 调查

1. **task-skip 在 grasp 门槛结构上救不了
   descend_contact**：grasp curriculum=0，每臂
   1 个任务，attempts 耗尽时 task_skip_available
   恒 False，_fail_or_skip 只能终态失败。75 号
   "换任务救回"的前提在单任务技能不成立（整任务
   多行时才成立）。
2. **task-skip 有害机制**：v26 pregrasp peer-wait
   'skip' 只受 PHASE_EXITS 门控，无条件把当前
   slot 加入 skipped_slots 并 attempts=0。单任务
   下 select 无 pick（唯一任务被跳过）→ 解跳全部
   + attempts 重置 0 → skip/unskip 无界循环烧到
   780 时域。700000 关 task-skip 时 select 忽略
   skipped_slots 故成功；开则 churn 成 timeout。
   700011（pregrasp/descend timeout）同机制。
3. **descend_contact 真根因不在横向**：盲表钳制
   后仍双臂烧完 attempts，说明 stage2 单指接触
   不是偏移超余量；hover-raise 只在 stage<2
   触发（77 号未触发与此一致），stage2 接触的
   重试维度只有横向，定向/盲表都不收敛。缺 z
   维度：手指底压盒顶深度不随重试减小。

## 修复（三件，默认全开，独立消融）

1. **skip 守卫** `EPR_V27_SKIP_GUARD`：skip 只在
   真有其他未 done 未跳过任务且每臂 skip 预算
   （2 次）未耗尽时允许（skip_allowed 纯函数）；
   peer-wait 无处可跳时继续等（行锁绝不覆盖）；
   解跳不再重置 attempts。单任务技能 skip 全禁，
   churn 结构消除。
2. **stage2 接触 z 抬升** `EPR_V27_CONTACT_Z`：
   每次 stage2 护栏触发 contact_retries+1，硬
   下限 below_top 8→5→3mm，手指底压入深度逐轮
   减小；新任务 attempts=0 时清零。
3. diagnose 新增 --no-v27-skip-guard /
   --no-v27-contact-z + ablation 字段。

成功判定零改动。全部合成自检（test_v27），未跑仿真。

## 预期与风险

- 700000 应恢复关 task-skip 的成功路径（skip
  全禁等价）；700011 peer-wait 不再 churn。
- 700013/700018 靠 z 抬升救回任一即 force
  ≥0.85。风险：below_top 3mm 指垫重叠变小
  滑脱，看 placed；整任务多行时 skip 预算 2
  可能不够，extended/串联数据再判。
