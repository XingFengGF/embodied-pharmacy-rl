# 93 v31 力口径离群与 extended 判定调查（2027-01-01）

接 90/91 号回传。extended 默认尖峰 0、placed/force
17/20、timeout 3/20 超 88 号上限停第 1 步；lift_carry
eval 1.000/1.000，place eval placed 1.000/force 0.8947
但 peak p95 130.11N，collect peakF mean 147/160N、
p95 644/1143N、crush 0。

## 1. 离群大力：统计口径错，不是真大力

`stat['peak_force']` = merge_peak(reset trace, skill peak)，
reset trace 含 expert pre-roll 全程。lift_carry/place 的
pre-roll 就是专家完整抓取+搬运，其接触尖峰全折进
peak_force；而 force 口径判定用 force_peak_force（skill
步 + reset/jitter，pre-roll 明确排除）且分母只算 usable
（pre-roll-ok）局。metrics/diagnose 的 p95 却对全部局
（含 pre-roll 失败局）的 peak_force 取分位——两套口径
混报。place force 0.8947=17/19 与 p95 130N 因此不矛盾：
17 局力成功局的 pre-roll 尖峰照样进 p95。crush 0 也
一致：crush 只认被持有盒的挤压，pre-roll/非持有臂的
指尖净接触力（env.forces = 指尖 link 净力范数，含撞
箱壁/邻盒）不触发 crush。skill 步内 peak 同样是双臂
最大值、含非目标接触，这部分与 force 口径一致（保守），
不动。

修复（纯统计，成功判定/训练数据零改动）：
skill_cfg.force_peak_stats 按口径拆分（force/skill/
pre-roll/reset/overall，force 只算 usable）；train_skills
collect/eval peak mean/p95 改 force 口径，pre-roll p95
单列新字段；diagnose peak_force_p95 同改，overall/
pre-roll p95 并列保留归因。旧 run 的 p95 数字不可与
新口径直接比，force/placed 率不受影响、不用复训。

## 2. 演示条数与 training_record

演示过滤本来就存在：BC 只收 success 局，success 即力
口径（placed 且 force_peak≤18N），placed 但 >18N 的局
自动被滤——只是没计数输出。v31 metrics 新增
demo_kept_episodes/steps、demo_filtered_episodes、
demo_force_filtered_episodes（placed 但超力被滤）、
transition_frac_mean；training_record.md 跑完由实测行
回填（training_record_measured），不再留 TODO。

## 3. extended timeout 与 grasp 放行建议

cap12 对 rel 10-13° 局救一丢一（700012 尖峰消、700000
成功变 timeout、700015 尖峰消仍 timeout），stage2 限速
必要（noslow 复现 2 尖峰）、nocap12 带回 1 尖峰。默认
组 placed/force 17/20=0.85、尖峰 0，timeout 3/20 是
唯一超限项。grasp 时域 780 = 干净路径超时和 760+20，
本就装不下完整重试周期，extended 大 rel 局靠 fast-retry
省周期；再抬时域会挤压串联 9000 步预算且掩盖周期成本，
本轮不抬。20 局样本 timeout 3 vs 上限 2 是一局差，
不足以判退化超红线：建议直接跑 88 号第 2 步
extended 50 + current 100，用 50 局退化（对 current
force）≤15pp + current force≥0.85/placed≥0.90 作放行
判定（current 已测 0.89/0.90）。按 20 局外推 extended
force 0.85、退化约 4pp，大概率放行；若 50 局退化
>15pp 再议 rel 10-13° 区杠杆（重试周期/时域），不先
改专家。注意 grasp 演示只采 current tier，extended
泛化靠 DAgger 混合与串联评估暴露，记录在案。

## 4. 下一步

94 号：自检 → 88 号第 2 步复测判定 → 放行则 grasp
开训（--expert-gate 0.85）→ 三技能 ckpt 合并目录 →
串联评估 smoke（selection 种子，决策块 970000 不碰）。
lift_carry/place 已有 best ckpt 不复训（统计修正不影响
权重）；place force 0.8947 的 2 局力失败待串联评估看
是否复现。
