# 87 v30 hand_yaw 16° 尖峰调查 + 修复（2027-01-01）

## 86 号回传判读

extended 消融 20 局：默认 placed 0.90/force 0.85，
700000/700011 被救回（hand_yaw 16°），但 >18N 率 10%
超 4% 线停在第 1 步。尖峰 2 局均左臂 descend stage2、
hand_yaw 16°、单步 30.3/27.9N：700012 rel 3.1° xy_err
1.6mm（v28 同种子成功 peak 15.65），700015 rel 7.5°
xy_err 0.5mm（v28 成功 peak 9.26）。关 hand-yaw 组尖峰 0。
fast-retry 单独 0.80 与 v28 相同，组合才抬 placed，
代价新添 2 局尖峰失败。

## 调查

1. **不是 rel 角部接触**：两尖峰 rel 3.1/7.5°、xy 对齐，
   与 v23 簇 B（stage2 对齐下压）同形。变量只有绝对
   hand yaw 8°→16°。
2. **v19 慢速保护被 rel 压小绕过**：stage2 慢速触发是
   pos_err<25mm（ps 0.22）或 |rel|≥8°（ps 0.16）。v28
   两局 rel 11.1/15.5° 全程 ps≥0.16；v29 rel 压到
   3.1/7.5° 后 25mm 外 ps 回 0.10 全增益（≤7.5mm/步），
   旋转手指以全速下压邻盒/盒顶，单步 28-30N（t=36/37，
   stage2 早期）。hand16 的收益（rel 降）和代价（慢速
   保护丢失）是同一机制。
3. **几何余量**：指尖横向位移 ~L·sin(yaw)，16° 比 8°
   多 ~12mm（L~90mm），伸向邻行；cap 12° 多 ~6mm。
   救回局盒 yaw ~16-20° 时 cap12 rel 4-8°，仍退出
   predict/corner 区（≥8° 边界）；尖峰局盒 19.1/23.5°
   cap12 rel 7.1/11.5°，后者重回 v19 慢速区。

## 修复（两件，默认全开，独立消融）

1. **有利侧上限 16°→12°** `EPR_V30_YAW_CAP12`：不利侧
   净空限幅上限同步 12°，下限 8° 不变。关 = v29 16°。
2. **hand_yaw>8° stage2 限速** `EPR_V30_STAGE2_SLOW`：
   |grasp_yaw|>8° 时 stage2 ps≥0.22（v19 末段档）全程，
   不再只看 rel。关 = v29 行为。
   单 cap12 不够（rel 7.1° 仍绕过慢速），单限速保留
   16° 指尖位移；两件叠加才同时压位移和速度。
3. diagnose 新增 --no-v30-yaw-cap12/--no-v30-stage2-slow
   + ablation 字段。

成功判定零改动。全部合成自检（test_v30 新增 19 项），
未跑仿真。

## 预期与风险

- 目标：extended 20 局尖峰 0、>18N 率 ≤4%，
  700000/700011 仍救回，700012/700015 回成功；
  进第 2 步 extended 50+current 100，退化 ≤15pp 且
  current ≥0.85 放行。
- 风险：cap12 救回局 rel 回升到 8° 边界，close 税
  部分回来；stage2 限速拉长 descend 步数（ps 0.22
  约多 10-20 步/尝试），timeout 可能回升。88 号判定：
  尖峰仍 >4% 或 timeout 回到 3/20 停下。
