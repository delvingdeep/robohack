"""Download the YAM arm meshes the station model references (i2rt, MIT license).

    uv run python -m robohack.sim.fetch_meshes

The station's calibrated model (assets/station/model*.xml) names base.stl and
link1.stl .. link5.stl but does not ship them. They are i2rt's YAM v1 meshes.
The simulator also mounts i2rt's linear_4310 gripper (the one on the station) so its
fingers can move. Everything is pinned to one commit so the geometry never changes.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

COMMIT = "efd1e43186abfc5a9659d8d50823dbc900198447"
BASE = f"https://raw.githubusercontent.com/i2rt-robotics/i2rt/{COMMIT}"
ARM = "i2rt/robot_models/arm/yam/v1/assets"
FILES = {f"{n}.stl": f"{ARM}/{n}.stl" for n in ("base", "link1", "link2", "link3", "link4", "link5")}
GRIPPER = "i2rt/robot_models/gripper/linear_4310"
FILES["linear_4310/linear_4310.xml"] = f"{GRIPPER}/linear_4310.xml"
FILES.update({f"linear_4310/assets/{n}.stl": f"{GRIPPER}/assets/{n}.stl" for n in ("gripper", "tip_left", "tip_right")})
FILES["LICENSE"] = "LICENSE"

MESH_DIR = Path(__file__).resolve().parent.parent / "assets" / "yam"


def missing() -> list[str]:
    return [name for name in FILES if not (MESH_DIR / name).exists()]


def main() -> None:
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for name, src in FILES.items():
        dst = MESH_DIR / name
        if dst.exists():
            continue
        data = urllib.request.urlopen(f"{BASE}/{src}", timeout=60).read()
        if name.endswith(".stl") and len(data) < 1000:
            raise RuntimeError(f"{src}: unexpected {len(data)}-byte response")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        print(f"{name}: {len(data) // 1024} KiB")
    print(f"meshes in {MESH_DIR}")


if __name__ == "__main__":
    main()
