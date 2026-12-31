# 65 v23 stage0 碰撞调查 + 修复（2026-12-31）

## 64 号回传判读

z 硬下限 + 导纳加大把尖峰 26→13、p95 33.2→24.7N（关
zfloor 尖峰 20、关 admit2 尖峰 21），但 force 仍 0.75、
placed 0.80。尖峰窗口两簇：

- 簇 A（9/13）：desc_stage=0、t=3、xy_err=90.0mm、峰值前
  fmax=0、峰值 22.3-26.3N。
- 簇 B（4/13）：desc_stage=2、xy_err=0.3mm、t=44、峰值前
  fmax 6.9-8.1N、峰值 18.0-24.6N 单步跳变。

## 调查（静态几何，先调查后实施）

1. **xy_err 90mm = pregrasp 偏移本身**。pregrasp =
   grasp - 0.09*a_w + 35mm z（a_w=[0,1,0] 朝箱内）。簇 A
   不是深入箱内撞，而是 descend 入口 stage0 升 z 的头两步
   就撞（t=3、力在 act() 开头采样，肇事是第 1-2 步）。
2. **起始悬停净空名义 18mm，实际被吃掉大半**。pregrasp
   TCP z = grasp(top-12)+35 = top+23mm，指底约 TCP-5mm =
   top+18mm。箱内行距 62mm（inner_y 2.508-2.692，三行
   iy0+30/中心/iy1-30）；后排目标的 pregrasp TCP 落在
   前/中排之间，张开的手指（前伸越过 pinch_ahead 20mm、
   闭合轴包络 89mm）与中排盒 footprint 重叠。倾斜随机
   0.10rad 抬高 100mm 盒边约 5mm、PD 下沉约 4mm、top_z
   估计误差数 mm，18mm 名义净空所剩无几。
3. **stage0 升 z 本身不软**：cap 3mm/步、pos_step 0.020
   （增益 0.75），同时旋转 servo 全增益对 R_grasp。手指
   若已贴邻盒顶/角部或箱壁，上升即刮擦，单步 22-26N。
4. **hover 高度也不够**：hz=top+40mm，stage1 要在行上方
   平移 90mm，指底净空约 35mm，同样被倾斜/下沉/误差吃掉。
5. 簇 B 是 v22 预案的临界情形：对齐下压、目标深度
   12mm 仍单步跳过 18N（62 号已写下一步 top-8mm）。

结论：不是起始姿态在箱壁里，而是接近走廊整体太低 +
stage0/1 太硬。杠杆是抬走廊 + stage0/1 限速软增益，
簇 B 抬下限。

## 修复组合（独立消融，默认全开）

| 件 | 开关 | 内容 |
|---|---|---|
| 走廊抬升 | `EPR_DESCEND_V23_HOVER` | pregrasp z 偏移 35→55mm；hover top+40→top+60mm（grasp+30→+50mm） |
| stage0/1 软化 | `EPR_DESCEND_V23_STAGE0` | stage0/1 cap 3→1.5mm/步；pos_step 0.020→0.040（增益减半） |
| 下限再抬 | `EPR_DESCEND_V23_ZFLOOR8` | 硬下限 top-12→top-8mm（侧放 top-6 不变）；指底约 top-13，侧面接触带约 13mm，PD 深度 12→8mm |

纯函数在 descend_ctrl.py（pregrasp_z_off / hover_z /
stage01_cap / stage01_pos_step，hard_floor_z 新增 below_top
参数，默认 None = v22 行为）。

## 门槛 A 不回归论证

直立盒无倾斜/邻盒重叠时走廊抬升只多走约 20mm 上升+
平移，stage0/1 变慢约数步，descend 超时 240 步预算内；
下限 top-8 捏取在上段，接触带约 13mm。风险：捏取再上移
4mm 滑脱率、pregrasp 抬高后感知刷新/行锁时序、stage1
平移变慢吃时域——66 号小样本看 placed/timeout。

## 风险（待 66 号验证）

- 簇 A 若真因是实际 TCP 大幅滞后 tgt（PD 跟踪误差远超
  估计），抬走廊 20mm 可能仍不够；窗口 t/stage/xy 分布
  是否消失是判据。
- top-8 接触带 13mm，close 时盒可能被推出/滑脱，placed
  下降则回退 top-10 折中（需上游定，不自动）。
- 全部合成自检，不保证过 0.85。
