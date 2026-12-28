# -*- coding: utf-8 -*-
"""Merge Galbot G1 (copied into assets/robots/galbot_g1) with the pharmacy scene.

Output: mjcf/pharmacy_with_g1.xml  (60 free-body medicines + G1 mobile manipulator)
Run:  python scripts/build_scene_with_robot.py [robot_x robot_y]
"""
import os, sys, copy, json, math
import xml.etree.ElementTree as ET

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHARM_XML = os.path.join(PROJ, 'mjcf', 'pharmacy_scene.xml')
G1_XML = os.path.join(PROJ, 'assets', 'robots', 'galbot_g1', 'galbot_one_golf.xml')
OUT_XML = os.path.join(PROJ, 'mjcf', 'pharmacy_with_g1.xml')
ROBOT_ASSET_PREFIX = '../assets/robots/galbot_g1/'

ROBOT_X = float(sys.argv[1]) if len(sys.argv) > 1 else 0.90
ROBOT_Y = float(sys.argv[2]) if len(sys.argv) > 2 else 1.78
ROBOT_Z = 0.034366
# G1's local forward axis is +X (head offset +0.107 x, arms spread along local +-Y).
# Yaw +90 deg about Z makes it face +Y (towards the back-wall shelves).
ROBOT_QUAT = '0.7071068 0 0 0.7071068'


def names_in(elem, attrs=('name',)):
    out = []
    for e in elem.iter():
        for a in attrs:
            v = e.get(a)
            if v:
                out.append(v)
    return out


def main():
    ph = ET.parse(PHARM_XML)
    proot = ph.getroot()
    g1 = ET.parse(G1_XML).getroot()

    # --- 1) G1 defaults (rename classes to avoid clashing with pharmacy classes)
    g1_def = g1.find('default')
    robot_def = None
    for d in g1_def.findall('default'):
        if d.get('class') == 'robot':
            robot_def = copy.deepcopy(d)
    assert robot_def is not None, 'robot default class not found'
    robot_def.set('class', 'g1_robot')
    for d in robot_def.findall('default'):
        if d.get('class') == 'visual':
            d.set('class', 'g1_visual')
        elif d.get('class') == 'collision':
            d.set('class', 'g1_collision')
            # robot collision geoms live in their own geom group (5) so the robot-mounted depth
            # raycasts can whitelist only the scene (groups 0-4) and never see the robot itself
            for gg in d.findall('geom'):
                gg.set('group', '5')
    proot.find('default').append(robot_def)

    # --- 2) G1 assets (textures / materials / meshes) with rewritten paths
    g1_asset = g1.find('asset')
    p_asset = proot.find('asset')
    n_assets = 0
    for child in g1_asset:
        # skip G1's own skybox texture and its unused groundplane material/texture
        if child.tag == 'texture' and child.get('type') == 'skybox':
            continue
        if child.get('name') == 'groundplane':
            continue
        c = copy.deepcopy(child)
        if c.tag == 'mesh' and c.get('inertia') is not None:
            del c.attrib['inertia']  # unsupported by motrixsim, ignored anyway
        f = c.get('file')
        if f:
            c.set('file', ROBOT_ASSET_PREFIX + f.replace('\\', '/'))
        p_asset.append(c)
        n_assets += 1

    # --- 3) G1 robot body
    g1_wb = g1.find('worldbody')
    base_body = None
    for b in g1_wb.findall('body'):
        if b.get('name') == 'base_link':
            base_body = copy.deepcopy(b)
    assert base_body is not None, 'base_link not found in G1 worldbody'
    base_body.set('childclass', 'g1_robot')
    base_body.set('pos', '%.6f %.6f %.6f' % (ROBOT_X, ROBOT_Y, ROBOT_Z))
    base_body.set('quat', ROBOT_QUAT)
    # rename geom classes inside robot subtree
    for g in base_body.iter('geom'):
        cls = g.get('class')
        if cls == 'visual':
            g.set('class', 'g1_visual')
        elif cls == 'collision':
            g.set('class', 'g1_collision')
    proot.find('worldbody').append(base_body)

    # --- 4) G1 actuators
    act = copy.deepcopy(g1.find('actuator'))
    proot.append(act)

    # --- 4a) G1 gripper joint coupling constraints ---
    # The gripper actuator drives only the main knuckle joint; the remaining
    # finger/knuckle joints of each hand are tied to it by these equality
    # constraints. Without them the fingers are passive and not linked.
    g1_eq = g1.find('equality')
    if g1_eq is not None:
        eq = proot.find('equality')
        if eq is None:
            eq = ET.SubElement(proot, 'equality')
        for je in g1_eq.findall('joint'):
            eq.append(copy.deepcopy(je))

    # --- 4b) sensors / cameras on G1 (all mounts computed from the G1 rest pose)
    def get_body(name):
        for b in base_body.iter('body'):
            if b.get('name') == name:
                return b
        raise KeyError(name)

    def add_child(body, elem):
        # MJCF body children: inertial/joint/geom/site/camera first, nested bodies last
        idx = 0
        for i, ch in enumerate(list(body)):
            if ch.tag != 'body':
                idx = i + 1
        body.insert(idx, elem)

    def sub(parent, tag, **attrs):
        return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})

    # Local quats below were computed with mujoco (mju_mat2Quat) from the G1 rest pose:
    #   local_R = R_body_world^T @ R_desired_world
    # IMU on torso (site axes aligned with base_link: X forward, Y left, Z up)
    add_child(get_body('torso_base_link'), ET.Element('site', {
        'name': 'imu_site', 'pos': '0 0 0', 'quat': '-0.5 0.5 0.5 0.5',
        'type': 'sphere', 'size': '0.01', 'rgba': '0 1 0 1'}))
    # Mid-360 lidar mount on chassis_lidar position (site frame: +Z fwd, +Y up, +X side)
    add_child(get_body('base_link'), ET.Element('site', {
        'name': 'lidar_site', 'pos': '0.235 0 0.2144', 'quat': '0.5 0.5 0.5 0.5',
        'type': 'sphere', 'size': '0.02', 'rgba': '1 0 0 1'}))
    # Head RGB-D camera at the lens bar of head_link2 (optical frame: +Z fwd, +X right, +Y down)
    # lens bar mesh sits at local (0.087, -0.049, 0), world (0.900, 1.974, 0.983) at rest, facing +Y
    add_child(get_body('head_link2'), ET.Element('site', {
        'name': 'head_camera_site', 'pos': '0.092 -0.049 0', 'quat': '0.7071 0 0.7071 0',
        'type': 'sphere', 'size': '0.005', 'rgba': '0 0 1 1'}))
    add_child(get_body('head_link2'), ET.Element('camera', {
        'name': 'head_camera', 'pos': '0.092 -0.049 0', 'quat': '0 -0.7071 0 0.7071'}))
    # Wrist cameras (look along the gripper approach axis, from camera link to TCP)
    for side, q_opt, q_cam in (
            ('left', '0.9599 -0.0347 -0.1380 0.2415', '0.0347 0.9599 0.2415 0.1380'),
            ('right', '0.2415 -0.1380 -0.0347 0.9599', '0.1380 0.2415 0.9599 0.0347')):
        body = get_body('%s_wrist_camera_link' % side)
        add_child(body, ET.Element('site', {
            'name': '%s_wrist_camera_site' % side, 'pos': '0 0 0', 'quat': q_opt,
            'type': 'sphere', 'size': '0.005', 'rgba': '0 0 1 1'}))
        add_child(body, ET.Element('camera', {
            'name': '%s_wrist_camera' % side, 'pos': '0 0 0', 'quat': q_cam}))
    # Chassis ultrasonic sensor mounts (8 probes: 2 per side, matching G1 real hardware layout).
    # Simulated in MotrixSim with 1x1 pinhole raycastcamera (near-field range sensor).
    def optical_quat(yaw_deg):
        # optical frame: +Z forward along yaw in base XY plane, +Y down (-Z base), +X right
        a = math.radians(yaw_deg)
        dx, dy = math.cos(a), math.sin(a)
        # columns: x_opt=(sin,-cos,0), y_opt=(0,0,-1), z_opt=(dx,dy,0)
        r11, r12, r13 = dy, 0.0, dx
        r21, r22, r23 = -dx, 0.0, dy
        r31, r32, r33 = 0.0, -1.0, 0.0
        tr = r11 + r22 + r33
        if tr > 0:
            s = math.sqrt(tr + 1.0) * 2
            return 0.25 * s, (r32 - r23) / s, (r13 - r31) / s, (r21 - r12) / s
        if r11 > r22 and r11 > r33:
            s = math.sqrt(1.0 + r11 - r22 - r33) * 2
            return (r32 - r23) / s, 0.25 * s, (r12 + r21) / s, (r13 + r31) / s
        if r22 > r33:
            s = math.sqrt(1.0 + r22 - r11 - r33) * 2
            return (r13 - r31) / s, (r12 + r21) / s, 0.25 * s, (r23 + r32) / s
        s = math.sqrt(1.0 + r33 - r11 - r22) * 2
        return (r21 - r12) / s, (r13 + r31) / s, (r23 + r32) / s, 0.25 * s

    us_specs = [
        ('front_left', 18.0), ('front_right', -18.0),
        ('left_left', 72.0), ('left_right', 108.0),
        ('back_left', 162.0), ('back_right', 198.0),
        ('right_left', 252.0), ('right_right', 288.0),
    ]
    us_radius = 0.31
    us_z = 0.12
    us_sites = []
    for uname, yaw in us_specs:
        a = math.radians(yaw)
        qw, qx, qy, qz = optical_quat(yaw)
        sname = 'ultrasonic_%s_site' % uname
        us_sites.append(sname)
        add_child(get_body('base_link'), ET.Element('site', {
            'name': sname,
            'pos': '%.4f %.4f %.4f' % (us_radius * math.cos(a), us_radius * math.sin(a), us_z),
            'quat': '%.6f %.6f %.6f %.6f' % (qw, qx, qy, qz),
            'type': 'sphere', 'size': '0.006', 'rgba': '0 1 1 1'}))

    # Fingertip touch sites (finger collision mesh spans x 0.0055..0.0373 in link frame)
    for side in ('left', 'right'):
        for finger in ('r', 'l'):
            body = get_body('%s_gripper_%s_finger_link' % (side, finger))
            add_child(body, ET.Element('site', {
                'name': '%s_gripper_%s_touch_site' % (side, finger),
                'pos': '0.035 0 0', 'type': 'sphere', 'size': '0.008', 'rgba': '1 0 1 1'}))

    # lidar profile (Livox Mid-360-like: 360 deg x -7..52 deg, 10 Hz, 40 m cutoff)
    sub(p_asset, 'lidar', name='mid360_profile', cutoff='40', pattern='grid',
        hscan='360', vscan='32', hrange='-180 180', vrange='-7 52')

    # <sensor>: restore G1's 25 jointvel + IMU + lidar + 3 depth cameras + 4 fingertip touch
    sensor = ET.Element('sensor')
    for ch in g1.find('sensor'):
        sensor.append(copy.deepcopy(ch))
    sub(sensor, 'accelerometer', name='imu_accel', site='imu_site')
    sub(sensor, 'gyro', name='imu_gyro', site='imu_site')
    sub(sensor, 'velocimeter', name='imu_velocimeter', site='imu_site')
    sub(sensor, 'lidar', name='mid360_lidar', site='lidar_site', asset='mid360_profile',
        exclude='parentsubtree', returns='distance point', hz='10')
    for cam in ('head_camera_site', 'left_wrist_camera_site', 'right_wrist_camera_site'):
        sub(sensor, 'raycastcamera', name=cam.replace('_site', '_depth'), site=cam,
            projection='pinhole', width='64', height='48', intrinsics='50 50 32 24',
            near='0.05', far='6', update_period='0.0333333', exclude='parentbody',
            groups='0 1 2 3 4', returns='depth point')
    for side in ('left', 'right'):
        for finger in ('r', 'l'):
            sub(sensor, 'touch', name='%s_gripper_%s_touch' % (side, finger),
                site='%s_gripper_%s_touch_site' % (side, finger))
    # 8 virtual ultrasonic probes: 1x1 pinhole raycast, 3 m range, 10 Hz
    for sname in us_sites:
        sub(sensor, 'raycastcamera', name=sname.replace('_site', ''), site=sname,
            projection='pinhole', width='1', height='1', intrinsics='1 1 0.5 0.5',
            near='0.03', far='3.0', update_period='0.1', exclude='parentsubtree',
            returns='distance point')
    proot.append(sensor)

    # --- 5) model name (compiler@balanceinertia / option@integrator are not supported by motrixsim)
    proot.set('model', 'matrix_pharmacy_g1')

    # --- 6) duplicate-name check against the original pharmacy xml
    ph_orig = ET.parse(PHARM_XML).getroot()
    ph_names = set(names_in(ph_orig))
    g1_asset_names = set(names_in(g1_asset, ('name',)))
    clash_assets = ph_names & g1_asset_names
    g1_body_names = set(names_in(base_body))
    clash_bodies = set(names_in(ph_orig.find('worldbody'))) & g1_body_names
    print('G1 asset entries added:', n_assets, '| asset name clashes:', sorted(clash_assets)[:8],
          '| worldbody name clashes:', sorted(clash_bodies)[:8])

    ET.indent(proot, space='  ')
    xml_text = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(proot, encoding='unicode') + '\n'
    header = ('<!-- Generated by scripts/build_scene_with_robot.py from pharmacy_scene.xml + galbot_one_golf.xml -->\n'
              '<!-- Units: meter, Z up, origin = store floor center. Robot side = -Y. Robot at (%.3f, %.3f). -->\n'
              % (ROBOT_X, ROBOT_Y))
    lines = xml_text.split('\n', 1)
    open(OUT_XML, 'w', encoding='utf-8').write(lines[0] + '\n' + header + lines[1])

    # quick stats
    bodies = len(list(proot.iter('body')))
    geoms = len(list(proot.iter('geom')))
    joints = len(list(proot.iter('joint')))
    acts = len(list(act))
    sens = len(list(sensor))
    cams = len(list(proot.iter('camera')))
    print('WROTE', OUT_XML, '| bodies=%d geoms=%d joints=%d actuators=%d sensors=%d cameras=%d | robot at (%.2f, %.2f)' % (
        bodies, geoms, joints, acts, sens, cams, ROBOT_X, ROBOT_Y))


if __name__ == '__main__':
    main()
