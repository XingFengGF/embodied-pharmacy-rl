# -*- coding: utf-8 -*-
"""Load pharmacy_with_g1.xml in motrixsim, step it, read every G1 sensor and verify outputs.

Run:  & 'D:\\matrix sim\\motrixsim\\.venv\\Scripts\\python.exe' scripts\\test_robot_sensors.py
Out:  logs/robot_sensors_test.json
"""
import os, json
import numpy as np
import motrixsim as mx

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(PROJ, 'mjcf', 'pharmacy_with_g1.xml')
OUT = os.path.join(PROJ, 'logs', 'robot_sensors_test.json')


def main():
    model = mx.load_model(XML)
    data = mx.SceneData(model)
    names = []
    try:
        names = [s.name for s in model.sensors]
    except Exception:
        names = list(model.sensor_names) if hasattr(model, 'sensor_names') else []

    # camera names
    cams = []
    try:
        cams = [c.name for c in model.cameras]
    except Exception:
        try:
            cams = list(model.cameras.names)
        except Exception:
            cams = str(type(model.cameras))

    for _ in range(250):  # 0.5 s settle, lidar at 10 Hz gets several full scans
        mx.step(model, data)

    report = {'xml': XML, 'num_sensors': int(model.num_sensors), 'sensor_names': names,
              'scene_cameras': cams, 'sensors': {}}
    ok = True

    def val(name):
        v = np.asarray(model.get_sensor_value(name, data))
        return v.reshape(-1)

    # 1) 25 joint velocity sensors
    jv = {}
    jmax = 0.0
    for n in names:
        if n.startswith('vel_'):
            v = val(n)
            jv[n] = round(float(v[0]), 5)
            jmax = max(jmax, abs(float(v[0])))
    report['sensors']['jointvel'] = {'count': len(jv), 'max_abs': round(jmax, 5), 'sample': jv}
    ok = ok and len(jv) == 25

    # 2) IMU: accelerometer / gyro / velocimeter at rest
    acc = val('imu_accel'); gyro = val('imu_gyro'); vel = val('imu_velocimeter')
    report['sensors']['imu_accel'] = np.round(acc, 4).tolist()
    report['sensors']['imu_gyro'] = np.round(gyro, 4).tolist()
    report['sensors']['imu_velocimeter'] = np.round(vel, 4).tolist()
    # at rest site +Z is up -> accelerometer reads gravity reaction ~ +9.81 on Z
    ok = ok and abs(float(acc[2]) - 9.81) < 0.3 and float(np.abs(gyro).max()) < 0.05

    # 3) Mid-360 lidar (360 x 32 grid, stride 4: distance + point xyz)
    lidar = val('mid360_lidar').reshape(360, 32, 4)
    dist = lidar[..., 0]
    hit = dist >= 0
    pts = lidar[..., 1:4][hit]
    report['sensors']['mid360_lidar'] = {
        'raw_size': int(lidar.size), 'beams': 360 * 32, 'hits': int(hit.sum()),
        'hit_ratio': round(float(hit.mean()), 4),
        'dist_min': round(float(dist[hit].min()), 3) if hit.any() else None,
        'dist_median': round(float(np.median(dist[hit])), 3) if hit.any() else None,
        'dist_max': round(float(dist[hit].max()), 3) if hit.any() else None,
        'points_bbox': np.round(np.vstack([pts.min(0), pts.max(0)]), 3).tolist() if len(pts) else None,
    }
    ok = ok and hit.sum() > 1000

    # 4) 3 raycast depth cameras (64 x 48, returns "depth point" -> stride 4)
    for n in ('head_camera_depth', 'left_wrist_camera_depth', 'right_wrist_camera_depth'):
        v = val(n).reshape(48, 64, 4)
        d = v[..., 0]
        valid = d >= 0
        report['sensors'][n] = {
            'raw_size': int(v.size), 'pixels': 64 * 48, 'valid_pixels': int(valid.sum()),
            'depth_min': round(float(d[valid].min()), 3) if valid.any() else None,
            'depth_median': round(float(np.median(d[valid])), 3) if valid.any() else None,
            'depth_max': round(float(d[valid].max()), 3) if valid.any() else None,
        }
        ok = ok and valid.sum() > 100

    # 5) 4 fingertip touch sensors (no contact at rest -> 0)
    touch = {}
    for n in ('left_gripper_r_touch', 'left_gripper_l_touch',
              'right_gripper_r_touch', 'right_gripper_l_touch'):
        touch[n] = round(float(val(n)[0]), 5)
    report['sensors']['touch'] = touch
    ok = ok and all(abs(x) < 1e-6 for x in touch.values())

    # 6) 8 chassis ultrasonic probes (1x1 raycast, 3 m range)
    ultra = {}
    for n in names:
        if n.startswith('ultrasonic_'):
            v = val(n).reshape(-1)
            d = float(v[0]) if v.size else -1.0
            ultra[n] = round(d, 3)
    report['sensors']['ultrasonic'] = ultra
    ok = ok and len(ultra) == 8 and all((x < 0) or (0.03 <= x <= 3.0) for x in ultra.values())

    report['all_ok'] = bool(ok and model.num_sensors == 44)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(report, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('num_sensors=%d cameras=%s' % (model.num_sensors, cams))
    print('jointvel  count=%d max_abs=%.5f' % (len(jv), jmax))
    print('imu_accel=%s imu_gyro=%s imu_vel=%s' % (np.round(acc, 3), np.round(gyro, 4), np.round(vel, 4)))
    print('mid360_lidar hits=%d/%d ratio=%.3f dist[min/med/max]=%s' % (
        report['sensors']['mid360_lidar']['hits'], 360 * 32,
        report['sensors']['mid360_lidar']['hit_ratio'],
        (report['sensors']['mid360_lidar']['dist_min'], report['sensors']['mid360_lidar']['dist_median'],
         report['sensors']['mid360_lidar']['dist_max'])))
    for n in ('head_camera_depth', 'left_wrist_camera_depth', 'right_wrist_camera_depth'):
        r = report['sensors'][n]
        print('%-24s valid=%d/%d depth[min/med/max]=%s' % (
            n, r['valid_pixels'], r['pixels'], (r['depth_min'], r['depth_median'], r['depth_max'])))
    print('touch=%s' % touch)
    print('ultrasonic=%s' % ultra)
    print('ALL_OK=%s -> %s' % (report['all_ok'], OUT))


if __name__ == '__main__':
    main()
