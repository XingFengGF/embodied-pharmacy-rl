# 训练记录 grasp

| 项 | 本轮实测 | ABot-Sim 对照（外部摘要，未核原文） |
|---|---|---|
| 演示条数（成功局/采集局） | 423 kept / 432 usable（过滤 9，其中 placed 但 >18N 49） | 约 1000 条纯仿真轨迹 |
| 演示步数 / 过渡段占比 | 116454 步 / 0.219 | 长任务过渡段保留 |
| BC epochs / DAgger 轮次 | 160 / 6 轮 | 微调（细节未核） |
| placed 成功率（局数/种子块） | 0.6000（best round 5，selection 950000） | 真机 91.67%（拣选） |
| 力口径成功率（>18N 失败） | 0.5500 | 无对应口径 |
| crush 率 / 峰值力 p95 | 0.0000 / 96.30 N（force 口径，pre-roll p95 0.00 N 单列） | 无对应口径 |
| ckpt 文件 | ckpt_skill_grasp_best.npz / ckpt_skill_grasp.npz | - |

注：对照列仅作量级参考；初赛口径以 placed/力口径双报为准，判定种子块 970000 不参与选模。

