"""Run the station simulator.

    uv run python -m robohack.sim                  # interactive viewer at the home pose
    uv run python -m robohack.sim --key park       # ... at the park pose
    uv run python -m robohack.sim demo --gif pick.gif   # scripted pick, saved as a GIF

In the viewer, open the Control panel (right side) to drive each joint and gripper
actuator; double-click a body and Ctrl+drag to push objects around.
"""

from __future__ import annotations

import argparse

import numpy as np


def view(key: str) -> None:
    import mujoco
    import mujoco.viewer

    from robohack.sim.scene import build_model

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
    mujoco.viewer.launch(model, data)


def demo(gif: str | None) -> None:
    """Right arm picks the orange block straight down, lifts it, and sets it down 9 cm closer to the robot."""
    from PIL import Image

    from robohack.sim.env import StationSim
    from robohack.sim.layout import OBJECTS

    sim = StationSim()
    frames: list[np.ndarray] = []

    def snap() -> None:
        frames.append(np.hstack([sim.render("top"), sim.render("right_wrist")]))

    orig_step = sim.step

    def step(n: int = 1) -> None:  # record every control period
        for _ in range(n):
            orig_step()
            snap()

    sim.step = step
    block, _ = sim.object_pose("orange_block")
    grasp = dict(down=True, yaw=OBJECTS["orange_block"]["yaw"] + np.pi / 2)  # close across the short side
    drop = block + [-0.08, -0.05, 0.0]  # clear of the button

    sim.set_gripper("right", 1.0)
    sim.move_to(sim.ik("right", block + [0, 0, 0.12], **grasp))
    sim.move_linear("right", block, **grasp)
    sim.set_gripper("right", 0.0)
    sim.step(8)
    print(f"gripper closed at {sim.gripper('right'):.2f} open (block width / max opening)")
    sim.move_linear("right", block + [0, 0, 0.10], **grasp)
    lifted = sim.object_pose("orange_block")[0][2] - block[2]
    print(f"block lifted {lifted * 100:.1f} cm")
    sim.move_linear("right", drop + [0, 0, 0.10], **grasp)
    sim.move_linear("right", drop + [0, 0, 0.003], **grasp)
    sim.set_gripper("right", 1.0)
    sim.step(6)
    sim.move_linear("right", drop + [0, 0, 0.12], **grasp)
    moved = sim.object_pose("orange_block")[0] - block
    print(f"block moved by ({moved[0] * 100:+.1f}, {moved[1] * 100:+.1f}, {moved[2] * 100:+.1f}) cm "
          f"in {sim.time:.1f} s of sim time")

    if gif:
        imgs = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames[::2]]
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=200, loop=0)
        print(f"{len(imgs)} frames -> {gif}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m robohack.sim")
    ap.add_argument("mode", nargs="?", choices=["view", "demo"], default="view")
    ap.add_argument("--key", default="home", choices=["home", "park"])
    ap.add_argument("--gif", help="demo: save the top and right-wrist views as a GIF")
    args = ap.parse_args()
    if args.mode == "demo":
        demo(args.gif)
    else:
        view(args.key)


if __name__ == "__main__":
    main()
