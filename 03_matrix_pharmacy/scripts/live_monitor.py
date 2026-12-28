# -*- coding: utf-8 -*-
"""Sensor-channel monitor window (matplotlib) running in its own process.

Two earlier versions were too slow inside the training loop:
  * clearing + rebuilding 12 axes on every refresh  -> ~1 s per refresh
  * persistent artists + draw_idle/flush_events     -> ~210 ms per refresh (matplotlib Agg
    rasterisation of the whole figure on this machine), and plt.pause() alone blocked ~0.8 s
So the dashboard now lives in a separate process fed by a small snapshot queue: the training
loop only pickles a compact snapshot (rgb/depth/boxes/curves/text) and never waits for drawing.
That also puts the rendering on another CPU core.

Panels (3 x 4):
  wrist RGB + YOLO | depth 48x64 + projected boxes | finger forces | gripper opening
  right joint encoders | left joint encoders | TCP position + speed | TCP orientation
  perceived objects | training metrics | Phi / force / live curve | numeric readout
"""
import numpy as np


class SensorMonitor:
    def __init__(self, figsize=(13.6, 8.2), dpi=72):
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        self.plt = plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        plt.ion()
        self.fig = plt.figure(figsize=figsize, dpi=dpi, num='乱堆抓取训练监控 — 传感器分通道')
        gs = GridSpec(3, 4, figure=self.fig, hspace=0.52, wspace=0.34,
                      left=0.045, right=0.985, top=0.935, bottom=0.06)
        self.ax_cam = self.fig.add_subplot(gs[0, 0])
        self.ax_dep = self.fig.add_subplot(gs[0, 1])
        self.ax_force = self.fig.add_subplot(gs[0, 2])
        self.ax_grip = self.fig.add_subplot(gs[0, 3])
        self.ax_qr = self.fig.add_subplot(gs[1, 0])
        self.ax_ql = self.fig.add_subplot(gs[1, 1])
        self.ax_tcp = self.fig.add_subplot(gs[1, 2])
        self.ax_att = self.fig.add_subplot(gs[1, 3])
        self.ax_obj = self.fig.add_subplot(gs[2, 0])
        self.ax_train = self.fig.add_subplot(gs[2, 1])
        self.ax_phi = self.fig.add_subplot(gs[2, 2])
        self.ax_txt = self.fig.add_subplot(gs[2, 3])
        self._placed = False
        self._build()

    # ------------------------------------------------------------------ static artists
    def _build(self):
        plt = self.plt
        a = self.ax_cam
        a.set_title('腕部相机 RGB + YOLO', fontsize=8)
        a.axis('off')
        self.im_cam = a.imshow(np.zeros((480, 640, 3), dtype=np.uint8), aspect='auto', interpolation='nearest')
        self.cam_rects, self.cam_txt = [], []
        for _ in range(6):
            r = plt.Rectangle((0, 0), 1, 1, fill=False, ec='#ff4d4f', lw=1.4)
            r.set_visible(False)
            a.add_patch(r); self.cam_rects.append(r)
            t = a.text(0, 0, '', color='#ff4d4f', fontsize=6.0)
            t.set_visible(False)
            self.cam_txt.append(t)
        a = self.ax_dep
        a.set_title('深度 48x64 m', fontsize=8)
        a.axis('off')
        self.im_dep = a.imshow(np.ma.masked_all((48, 64)), cmap='turbo', vmin=0.16, vmax=0.55, aspect='auto',
                               interpolation='nearest')
        self.dep_rects = []
        for _ in range(6):
            r = plt.Rectangle((0, 0), 1, 1, fill=False, ec='#ffffff', lw=1.1)
            r.set_visible(False)
            a.add_patch(r); self.dep_rects.append(r)
        a = self.ax_force
        a.set_title('指力 N (红=右 蓝=左)', fontsize=8)
        self.l_force = [a.plot([], [], color=c, lw=1.2)[0] for c in
                        ('#e03131', '#ff8787', '#1971c2', '#74c0fc')]
        self.l_fsafe = a.axhline(10.0, color='#f08c00', ls='--', lw=0.9)
        self.l_fcrush = a.axhline(18.0, color='#c92a2a', ls=':', lw=0.9)
        self.t_fsafe = a.text(0.01, 0.98, 'F_safe', color='#f08c00', fontsize=6.0, transform=a.transAxes, va='top')
        a.set_ylim(0, 25); a.grid(alpha=0.25)
        a = self.ax_grip
        a.set_title('夹爪开合 m (绿R 青L) / 指令(紫)', fontsize=8)
        self.l_grip = [a.plot([], [], color=c, lw=1.2)[0] for c in ('#2b8a3e', '#0c8599', '#9c36b5')]
        a.set_ylim(-0.02, 1.15); a.grid(alpha=0.25)
        self.l_qr, self.l_ql = [], []
        for ax_, store, title in ((self.ax_qr, self.l_qr, '右臂 7 关节 rad'),
                                  (self.ax_ql, self.l_ql, '左臂 7 关节 rad')):
            ax_.set_title(title, fontsize=8)
            for j in range(7):
                store.append(ax_.plot([], [], lw=1.0)[0])
            ax_.grid(alpha=0.25)
        a = self.ax_tcp
        a.set_title('右臂 TCP 位置 m (xyz) + 速度(灰虚)', fontsize=8)
        self.l_tcp = [a.plot([], [], color=c, lw=1.2)[0] for c in ('#e8590c', '#2f9e44', '#1971c2')]
        a2 = a.twinx()
        self.l_vel = a2.plot([], [], color='#868e96', lw=0.9, ls='--')[0]
        a2.set_ylim(0, 1.0); a2.tick_params(labelsize=6)
        a.grid(alpha=0.25)
        a = self.ax_att
        a.set_title('TCP 姿态 approach xyz + yaw/90', fontsize=8)
        self.l_att = [a.plot([], [], color=c, lw=1.2)[0] for c in ('#e8590c', '#2f9e44', '#1971c2', '#9c36b5')]
        a.set_ylim(-1.15, 1.15); a.grid(alpha=0.25)
        a = self.ax_obj
        a.set_title('感知: conf/fconf/up_z/cos_front', fontsize=8)
        cols = ['#1971c2', '#0ca678', '#f08c00', '#9c36b5'] * 4
        self.bars = a.bar(np.arange(16), np.zeros(16), color=cols, width=0.75)
        labels = []
        for k in range(4):
            labels += ['O%d c' % k, 'O%d f' % k, 'O%d u' % k, 'O%d cF' % k]
        a.set_xticks(np.arange(16)); a.set_xticklabels(labels, rotation=90, fontsize=4.5)
        a.set_ylim(0, 1.08); a.grid(alpha=0.25, axis='y')
        a = self.ax_train
        a.set_title('训练指标', fontsize=8)
        self.l_train = [a.plot([], [], color=c, lw=1.2)[0] for c in
                        ('#7aa7ff', '#1f6feb', '#12a150', '#f08c00', '#9c36b5', '#e64980')]
        a.set_ylim(-40, 115); a.grid(alpha=0.25)
        a = self.ax_phi
        a.set_title('Phi(青) / 最大指力÷20(红) / 实时 Phi(橙)', fontsize=8)
        self.l_phi = [a.plot([], [], color=c, lw=1.2)[0] for c in ('#0c8599', '#e03131', '#ff922b')]
        a.set_ylim(-0.05, 1.15); a.grid(alpha=0.25)
        self.ax_txt.axis('off')
        self.t_txt = self.ax_txt.text(0.0, 1.0, '', va='top', ha='left', fontsize=5.3,
                                      family=['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                                      transform=self.ax_txt.transAxes)

    # ------------------------------------------------------------------ update from snapshot
    def update(self, snap):
        try:
            if not self._placed:
                self._placed = True
                try:
                    w, h = self.fig.get_size_inches() * self.fig.dpi
                    self.fig.canvas.manager.window.wm_geometry('%dx%d+%d+%d' % (int(w), int(h), 4, 4))
                except Exception:
                    pass
            self._upd_sensors(snap)
            self._upd_train(snap['hist'], snap.get('live_curve'))
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except Exception as exc:
            print('[view] monitor update failed:', repr(exc), flush=True)

    def _upd_sensors(self, snap):
        rgb = snap.get('rgb')
        if rgb is not None and rgb.shape == (480, 640, 3):
            self.im_cam.set_data(rgb)
        boxes = snap.get('boxes') or []
        cols = {'box': '#ff4d4f', 'bottle': '#40a9ff'}
        for k, r in enumerate(self.cam_rects):
            if k < len(boxes):
                x1, y1, x2, y2, kind, label = boxes[k]
                r.set_xy((x1, y1)); r.set_width(x2 - x1); r.set_height(y2 - y1)
                r.set_edgecolor(cols.get(kind, '#ffffff')); r.set_visible(True)
                tx = self.cam_txt[k]
                tx.set_position((x1 + 2, max(10, y1 - 4)))
                tx.set_text(label); tx.set_color(cols.get(kind, '#ffffff')); tx.set_visible(True)
            else:
                r.set_visible(False); self.cam_txt[k].set_visible(False)
        d = snap.get('depth')
        if d is not None:
            dd = np.ma.masked_where(~(d > max(0.02, float(snap.get('min_depth', 0.02)))), d)
            self.im_dep.set_data(dd)
        fx, fy, cx, cy = snap.get('intr', (579.41, 579.41, 320.0, 240.0))
        for k, r in enumerate(self.dep_rects):
            if k < len(boxes):
                x1, y1, x2, y2 = boxes[k][:4]
                u1 = 32 + 50 * ((x1 - cx) / fx); u2 = 32 + 50 * ((x2 - cx) / fx)
                v1 = 24 - 50 * ((cy - y1) / fy); v2 = 24 - 50 * ((cy - y2) / fy)
                r.set_xy((min(u1, u2), min(v1, v2))); r.set_width(abs(u2 - u1)); r.set_height(abs(v2 - v1))
                r.set_edgecolor('#ffffff' if boxes[k][4] == 'box' else '#ffe066'); r.set_visible(True)
            else:
                r.set_visible(False)
        s = snap['s']
        st = np.array(s['step'])
        if len(st) < 2:
            self.t_txt.set_text(snap.get('text', ''))
            return
        x0, x1 = st[0], max(st[-1], st[0] + 10)
        for ln, key in zip(self.l_force, ('fR0', 'fR1', 'fL0', 'fL1')):
            ln.set_data(st, s[key])
        self.ax_force.set_xlim(x0, x1)
        fs, fc = snap.get('fs', 10.0), snap.get('fc', 18.0)
        self.l_fsafe.set_ydata([fs, fs]); self.l_fcrush.set_ydata([fc, fc])
        self.t_fsafe.set_text('F_safe %.0f  F_crush %.0f' % (fs, fc))
        for ln, key in zip(self.l_grip, ('gR', 'gL', 'cmdR')):
            ln.set_data(st, s[key])
        self.ax_grip.set_xlim(x0, x1)
        q = np.array(s['qR']); ql = np.array(s['qL'])
        for j in range(7):
            self.l_qr[j].set_data(st, q[:, j]); self.l_ql[j].set_data(st, ql[:, j])
        for ax_ in (self.ax_qr, self.ax_ql):
            ax_.set_xlim(x0, x1); ax_.relim(); ax_.autoscale_view(scalex=False)
        p = np.array(s['tcp'])
        for j in range(3):
            self.l_tcp[j].set_data(st, p[:, j])
        self.l_vel.set_data(st, s['vel'])
        self.ax_tcp.set_xlim(x0, x1); self.ax_tcp.relim(); self.ax_tcp.autoscale_view(scalex=False)
        w = np.array(s['aw'])
        for j in range(3):
            self.l_att[j].set_data(st, w[:, j])
        self.l_att[3].set_data(st, np.degrees(np.arctan2(w[:, 0], w[:, 1])) / 90.0)
        self.ax_att.set_xlim(x0, x1)
        bars = snap.get('bars') or []
        for k in range(16):
            self.bars[k].set_height(max(0.0, bars[k]) if k < len(bars) else 0.0)
        self.t_txt.set_text(snap.get('text', ''))

    def _upd_train(self, hist, live_curve=None):
        if hist['ep']:
            ep = np.array(hist['ep'], dtype=float)
            ret = np.array(hist['ret']); succ = np.array(hist['succ'])
            phi = np.array(hist['phi']); fmax = np.array(hist['force'])
        else:
            ep = np.array([1.0]); ret = succ = phi = fmax = np.array([0.0])
        win = min(20, len(ret))
        ma = np.convolve(ret, np.ones(win) / win, mode='valid') if win > 1 else ret
        self.l_train[0].set_data(ep, ret)
        self.l_train[1].set_data(ep[win - 1:] if win > 1 else ep, ma)
        sma = np.convolve(succ, np.ones(win) / win, mode='valid') * 100.0 if win > 1 else succ * 100.0
        self.l_train[2].set_data(ep[win - 1:] if win > 1 else ep, sma)
        for j, key in enumerate(('grasp', 'lift', 'orient')):
            v = np.array(hist[key]) if hist[key] else np.array([0.0])
            self.l_train[3 + j].set_data(ep, np.convolve(v, np.ones(win) / win, mode='same') * 100.0)
        self.ax_train.set_xlim(1, max(2, ep[-1] + 1))
        self.ax_train.set_title('训练指标 — 共 %d 回合' % len(hist['ep']), fontsize=8)
        self.l_phi[0].set_data(ep, phi)
        self.l_phi[1].set_data(ep, fmax / 20.0)
        if live_curve is not None and len(live_curve) > 1:
            self.l_phi[2].set_data(np.arange(1, len(live_curve) + 1) / float(len(live_curve)) * max(1.0, ep[-1]),
                                   live_curve)
        self.ax_phi.set_xlim(1, max(2, ep[-1] + 1))

    def close(self):
        try:
            self.plt.close(self.fig)
        except Exception:
            pass


def _monitor_proc(q):
    """Child process entry: drain the snapshot queue and draw the newest one."""
    mon = SensorMonitor()
    try:
        while True:
            snap = q.get()
            if snap is None:
                break
            while True:                      # always draw the freshest snapshot
                try:
                    nxt = q.get_nowait()
                except Exception:
                    break
                if nxt is None:
                    snap = None
                    break
                snap = nxt
            if snap is None:
                break
            mon.update(snap)
    except KeyboardInterrupt:
        pass
    finally:
        mon.close()
