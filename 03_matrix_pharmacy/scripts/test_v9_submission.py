"""v9 self-checks (group ii): dry-run fails on missing parts, layout
validation rejects fake completeness, submission imports match
requirements. Stdlib only, no simulator."""
import os, sys, tempfile
from pathlib import Path

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
ROOT = Path(SCRIPTS).parents[1]
SUB = ROOT / 'competition_submission'
sys.path.insert(0, str(SUB))
from src.sim_adapter import validate_submission_layout  # noqa: E402


def _make_layout(base, complete=True):
    for d in ('src', 'scene_mjcf', 'model/weights', 'model/train',
              'model/records', 'robot_description'):
        (base / d).mkdir(parents=True, exist_ok=True)
    for f in ('run_control.py', 'run_model.py', 'README.md',
              'requirements.txt', 'model/MODEL.md'):
        (base / f).write_text('x', encoding='utf-8')
    if complete:
        (base / 'scene_mjcf' / 'scene.xml').write_text('<mujoco/>',
                                                       encoding='utf-8')
        (base / 'model' / 'weights' / 'ckpt.npz').write_bytes(b'\x00' * 16)
        (base / 'robot_description' / 'robot.xml').write_text('<mujoco/>',
                                                             encoding='utf-8')
    else:
        (base / 'model' / 'weights' / '.gitkeep').write_text('',
                                                            encoding='utf-8')
        (base / 'robot_description' / 'README.md').write_text('todo',
                                                             encoding='utf-8')


def main():
    n = 0
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        _make_layout(base, complete=True)
        layout = validate_submission_layout(base)
        assert all(layout.values()), layout; n += 1
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        _make_layout(base, complete=False)
        layout = validate_submission_layout(base)
        # fake completeness must be caught: no scene, .gitkeep-only
        # weights, README-only robot description
        assert not layout['scene_mjcf/scene.xml']; n += 1
        assert not layout['model/weights/ (real file)']; n += 1
        assert not layout['robot_description/ (real files)']; n += 1
    # dry-run returns non-zero on missing parts (source + behaviour via
    # the real package, which is currently incomplete pre-2027-01-01)
    tc = (SUB / 'src' / 'task_common.py').read_text(encoding='utf-8')
    dry = tc.split('if args.dry_run:')[1].split('adapter = MotrixSimAdapter')[0]
    assert dry.count('return 2') >= 2 and 'logger.error' in dry; n += 1
    assert 'dry-run: 提交结构完整' in dry; n += 1
    # submission src imports: numpy + stdlib only, matching requirements
    req = (SUB / 'requirements.txt').read_text(encoding='utf-8')
    assert 'numpy==2.5.1' in req; n += 1
    assert 'mujoco' in req  # boundary documented, not silently absent
    n += 1
    for py in (SUB / 'src').glob('*.py'):
        src = py.read_text(encoding='utf-8')
        for bad in ('import mujoco', 'import torch', 'import lerobot',
                    'from mujoco', 'from torch'):
            assert bad not in src, (py, bad)
        n += 1
    # IK mujoco import is lazy + actionable (training side only)
    ik = (ROOT / '03_matrix_pharmacy' / 'scripts'
          / 'g1_dual_arm_ik.py').read_text(encoding='utf-8')
    assert '_import_mujoco' in ik and 'training side only' in ik; n += 1
    assert '\nimport mujoco' not in ik; n += 1  # never top-level
    print('ALL V9 SUBMISSION CHECKS PASSED (%d checks)' % n)


if __name__ == '__main__':
    main()
