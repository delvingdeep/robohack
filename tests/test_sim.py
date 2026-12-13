"""Offline checks for the station simulator. Needs the meshes: uv run python -m robohack.sim.fetch_meshes"""

import mujoco
import numpy as np
import pytest

from robohack.kin.fk import StationFK
from robohack.sim.camera import STAMP_BOX
from robohack.sim.env import MAX_STEP_RAD, StationSim
from robohack.sim.layout import OBJECTS
from robohack.sim.randomize import randomize, restore


@pytest.fixture(scope="module")
def sim():
    return StationSim(seed=0)


def test_tcp_matches_station_fk(sim):
    """The sim's TCP is the safety layer's TCP for any joint configuration."""
    fk = StationFK()
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(sim.lo, sim.hi)
        sim.data.qpos[sim.qadr] = q
        mujoco.mj_kinematics(sim.model, sim.data)
        ee = fk.ee_poses(q.tolist())
        for arm in ("left", "right"):
            assert np.allclose(sim.ee_pose(arm)[0], ee[arm]["pos_m"], atol=1e-4)
    sim.reset()


def test_scene_settles_without_contact_at_home(sim):
    sim.reset()
    start = {n: sim.object_pose(n)[0] for n in OBJECTS}
    sim.step(20)
    for n in OBJECTS:
        assert np.linalg.norm(sim.object_pose(n)[0] - start[n]) < 0.005, n
    assert not [c for c in sim.contacts() if c[0].startswith(("left", "right")) or c[1].startswith(("left", "right"))]


def test_joint_step_clamp(sim):
    sim.reset()
    before = sim.joint_targets
    sim.set_joints(before + 1.0)
    assert np.max(np.abs(sim.joint_targets - before)) <= MAX_STEP_RAD + 1e-9


def test_pick_and_lift_orange_block(sim):
    sim.reset()
    block, _ = sim.object_pose("orange_block")
    grasp = dict(down=True, yaw=OBJECTS["orange_block"]["yaw"] + np.pi / 2)
    sim.set_gripper("right", 1.0)
    sim.move_to(sim.ik("right", block + [0, 0, 0.12], **grasp))
    sim.move_linear("right", block, **grasp)
    sim.set_gripper("right", 0.0)
    sim.step(8)
    assert 0.6 < sim.gripper("right") < 0.85  # holding the 72 mm side of the block
    sim.move_linear("right", block + [0, 0, 0.10], **grasp)
    assert sim.object_pose("orange_block")[0][2] - block[2] > 0.09


def test_realistic_render_and_randomize_restore(sim):
    sim.reset()
    nominal = sim.render("top")
    fields = {f: getattr(sim.model, f).copy() for f in ("geom_rgba", "light_dir", "cam_quat", "body_mass")}
    randomize(sim, np.random.default_rng(3))
    frame = sim.render("top", realistic=True)
    assert frame.shape == (360, 640, 3)
    x0, y0, x1, y1 = STAMP_BOX
    assert frame[y0:y1, x0:x1].mean() < 60  # black stamp box with white text
    restore(sim)
    sim.reset()
    for f, v in fields.items():
        assert np.array_equal(getattr(sim.model, f), v), f
    # Multisampled rendering is not bit-exact between calls (+-1 on a few pixels).
    assert np.abs(sim.render("top").astype(int) - nominal.astype(int)).max() <= 2
