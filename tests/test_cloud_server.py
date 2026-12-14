"""The perception API on a rendered top-camera frame (depth mode; no GPU models needed)."""

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from robohack.cloud.server import app  # noqa: E402
from robohack.pose.calib import StationCalib  # noqa: E402
from test_pose_synthetic import BOXES, _render  # noqa: E402

client = TestClient(app)


def test_health_reports_model_state():
    j = client.get("/health").json()
    assert j["ok"] and "image_models" in j


def test_perceive_top_frame():
    T = StationCalib().base_T_camera("top", "left")
    r = client.post("/perceive?camera=top&arm=left", content=_render(T).to_npz())
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["frame_id"] == "left_base"
    assert abs(j["table"]["height_m"] + 0.16) < 0.003
    assert len(j["objects"]) == len(BOXES)
    for o in j["objects"]:
        assert len(o["quat_wxyz"]) == 4 and "workspace_margin_m" in o
    assert j["free_spot"] is None or len(j["free_spot"]["pos_m"]) == 3


def test_bad_requests():
    assert client.post("/perceive", content=b"junk").status_code == 400
    T = StationCalib().base_T_camera("top", "left")
    body = _render(T).to_npz()
    assert client.post("/perceive?camera=left", content=body).status_code == 400  # wrist needs joints
    wall = _render(T)
    wall.depth_m[:] = 0.0  # no depth anywhere: nothing to find a table in
    assert client.post("/perceive?camera=top", content=wall.to_npz()).status_code in (400, 422)


def test_perceive_views_zip():
    import io, json, zipfile
    T = StationCalib().base_T_camera("top", "left")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("top.npz", _render(T).to_npz())
        z.writestr("left.npz", _render(T).to_npz())  # wrist without joints: skipped, not fatal
        z.writestr("request.json", json.dumps({"arm": "left"}))
    r = client.post("/perceive_views", content=buf.getvalue())
    assert r.status_code == 200, r.text
    j = r.json()
    assert "left" in j["skipped"] and len(j["objects"]) == len(BOXES)
    assert all(o["seen_by"] == ["top"] for o in j["objects"])


# --- model switching, compact frames, colour-only frames, demo page ----------------------

import io as _io  # noqa: E402
import json as _json  # noqa: E402
import zipfile as _zipfile  # noqa: E402

from PIL import Image as _Image  # noqa: E402

from robohack.cloud import models as _models  # noqa: E402
from robohack.pose import wire  # noqa: E402


class _FakeBoxes(_models.ImageModel):
    """Stand-in for a GPU model: one mask per prompt over the centre of the image."""
    name, description, uses_gpu = "fake", "test model", False

    def load(self):
        pass

    def predict(self, rgb, prompts):
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), bool)
        m[h // 3:2 * h // 3, w // 3:2 * w // 3] = True
        return [_models.Detection(p, 0.9, [w / 3, h / 3, 2 * w / 3, 2 * h / 3], m) for p in prompts]


_models.MODELS["fake"] = _FakeBoxes()


def _zip(files, request):
    buf = _io.BytesIO()
    with _zipfile.ZipFile(buf, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr("request.json", _json.dumps(request))
    return buf.getvalue()


def test_wire_roundtrip_is_small_and_exact_to_1mm():
    f = _render(StationCalib().top["left"])
    files = wire.encode(f)
    back = wire.decode(files)["top"]
    assert sum(map(len, files.values())) < len(f.to_npz()) / 4
    ok = np.isfinite(f.depth_m) & (f.depth_m > 0)
    assert np.nanmax(np.abs(back.depth_m[ok] - f.depth_m[ok])) <= 0.0006
    assert back.K == f.K


def test_compact_frames_give_the_same_poses_as_raw():
    f = _render(StationCalib().top["left"])
    raw = client.post("/perceive_views", content=_zip({"top.npz": f.to_npz()}, {"model": "depth"})).json()
    small = client.post("/perceive_views", content=_zip(wire.encode(f), {"model": "depth"})).json()
    a = sorted(o["pos_m"] for o in raw["objects"])
    b = sorted(o["pos_m"] for o in small["objects"])
    assert len(a) == len(b) == len(BOXES)
    assert np.allclose(a, b, atol=0.003)


def test_switching_models_and_rerun():
    f = _render(StationCalib().top["left"])
    assert client.post("/settings", json={"model": "fake", "prompts": "box, cup"}).json()["model"] == "fake"
    r = client.post("/perceive_views", content=_zip(wire.encode(f), {})).json()  # page's choice
    assert r["model"] == "fake" and r["prompts"] == ["box", "cup"]
    assert [d["label"] for d in r["detections_2d"]["top"]] == ["box", "cup"]
    client.post("/settings", json={"model": "depth", "pose6d": "refine"})
    again = client.post("/rerun").json()
    assert again["model"] == "depth" and again["pose6d_mode"] == "refine" and again["seq"] == r["seq"] + 1
    r_off = client.post("/perceive_views", content=_zip(wire.encode(f), {"pose6d": "off"})).json()
    assert r_off["pose6d_mode"] == "off"
    again2 = client.post("/rerun").json()  # stored request must not override /settings pose6d
    assert again2["pose6d_mode"] == "refine"
    client.post("/settings", json={"pose6d": "off"})
    assert len(again["objects"]) == len(BOXES)
    assert client.post("/settings", json={"model": "nope"}).status_code == 400


def test_colour_only_frames_get_2d_masks_and_images():
    buf = _io.BytesIO()
    _Image.new("RGB", (640, 360), (200, 200, 200)).save(buf, "JPEG")
    r = client.post("/perceive_views", content=_zip({"left.jpg": buf.getvalue()},
                                                     {"model": "fake", "prompts": ["apple"]})).json()
    assert r["mode"] == "2d" and r["detections_2d"]["left"][0]["label"] == "apple"
    assert "left" in r["skipped"]
    for kind in ("input", "depth", "output"):
        img = client.get(f"/latest/left/{kind}.jpg")
        assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
    assert "robohack perception" in client.get("/").text
    names = [m["name"] for m in client.get("/models").json()["models"]]
    assert {"depth", "gdino-sam2", "sam3", "fake"} <= set(names)


def test_unavailable_model_falls_back_to_depth_with_a_note():
    class Broken(_FakeBoxes):
        name = "broken"

        def load(self):
            raise ImportError("no torch here")
    _models.MODELS["broken"] = Broken()
    f = _render(StationCalib().top["left"])
    r = client.post("/perceive_views", content=_zip(wire.encode(f), {"model": "broken", "prompts": ["x"]})).json()
    assert r["model"] == "depth" and "no torch here" in r["model_error"]
    assert len(r["objects"]) == len(BOXES)


def test_detector_labels_map_back_to_prompts():
    m = _models.match_prompt
    prompts = ["red cube", "orange block", "yellow block"]
    assert m("orange block yellow block", prompts) == "orange block"
    assert m("red cube", prompts) == "red cube"
    assert m("cube", prompts) == "red cube"
    assert m("table", prompts) == "table"


def test_pose6d_sends_box_objects_and_maps_poses_back(monkeypatch):
    """With a stand-in FoundationPose service that returns the starting pose unchanged,
    box-shaped objects get a pose6d equal to their depth pose; others get none."""
    import io as _io
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from robohack.cloud import pose6d
    from robohack.pose import replay
    from robohack.pose.calib import StationCalib
    from robohack.pose.fuse import perceive_request

    seen = {}

    class Echo(BaseHTTPRequestHandler):
        def do_POST(self):
            z = np.load(_io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
            meta = _json.loads(str(z["meta"]))
            seen["n"], seen["masks"] = len(meta["objects"]), z["masks"].shape
            res = {"results": [{"key": o["key"], "mode": o["mode"], "pose_cam": o["init_cam"], "ms": 1.0}
                               for o in meta["objects"]]}
            body = _json.dumps(res).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(pose6d, "URL", f"http://127.0.0.1:{srv.server_port}")
    calib = StationCalib()
    frames, joints, truth = replay.frames(("top",), t=0.0, calib=calib)
    out, fused, scene = perceive_request(frames, {"arm": "left", "mask_arms": False}, calib)
    for i, o in enumerate(out["objects"]):  # name them as a model would
        o["label"] = "red cube" if i == 0 else "apple"
    pose6d.add_6d(out, fused, scene, lambda cam: calib.base_T_camera(cam, "left"), "refine")
    srv.shutdown()
    assert seen["n"] == 1 and seen["masks"][0] == 1
    with6d = [o for o in out["objects"] if "pose6d" in o]
    assert len(with6d) == 1 and with6d[0]["label"] == "red cube"
    p = with6d[0]["pose6d"]
    assert p["moved_mm"] < 0.5 and p["tilt_deg"] < 0.5 and p["shape"] == "box"


def test_canonical_box_rotation_undoes_symmetric_flips():
    from robohack.cloud.pose6d import canonical_box_rotation
    from scipy.spatial.transform import Rotation

    ref = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    flip = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    quarter = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    box, cube = np.array([0.08, 0.03, 0.03]), np.array([0.05, 0.05, 0.05])
    assert np.allclose(canonical_box_rotation(ref @ flip, ref, box), ref, atol=1e-6)
    assert np.allclose(canonical_box_rotation(ref @ quarter, ref, cube), ref, atol=1e-6)
    tilted = ref @ Rotation.from_euler("y", 20, degrees=True).as_matrix()  # a real tilt stays
    assert np.allclose(canonical_box_rotation(tilted @ flip, ref, box), tilted, atol=1e-6)


def test_cosmos_stream_describe_and_side_channel_3d_collector(tmp_path, monkeypatch):
    from robohack.cloud import collector, server, vlm

    class _FakeCosmos(vlm.StreamReasoner):
        def __init__(self):
            self.name = "fake-cosmos3"
            self.description = "test cosmos3"
            self.thinking = True
            self.backend = vlm._HFWeights("fake/cosmos3")
            self.backend.loaded, self.backend.device = True, "cpu"

        def generate(self, images, prompt):
            return (
                "<think>Checking tabletop boxes and depth.</think>\n"
                '{"phase": "rearranged", "summary": "Boxes standing cleanly on the table.", '
                '"arms_and_human": "Both arms clear.", "changes": "New capture.", '
                '"risks_or_limits": "None.", "ready_to_act": true, "collect_worthy": true, '
                '"data_tags": ["cosmos3", "3d_boxes"], "next_step": "Record 3D sample."}'
            )

    monkeypatch.setitem(vlm.STREAM_MODELS, "fake-cosmos3", _FakeCosmos())
    col = collector.DatasetCollector(root=tmp_path)
    monkeypatch.setattr(server, "COLLECTOR", col)

    f = _render(StationCalib().top["left"])
    client.post("/settings", json={"model": "fake", "prompts": "box", "vlm_model": "fake-cosmos3",
                                   "vlm_mode": "on_demand", "collect_mode": "off", "collect_session": "ep_test"})
    client.post("/perceive_views", content=_zip(wire.encode(f), {"source": "live"}))

    desc = client.post("/describe?source=live", json={"goal": "Check 3D data quality"}).json()
    assert desc["phase"] == "rearranged" and desc["collect_worthy"] is True
    assert "Checking tabletop" in desc["reasoning"] and "cosmos3" in desc["data_tags"]

    snap = client.post("/dataset/snap?source=live").json()
    assert snap["dataset"]["count"] == 1 and snap["sample"]["points_3d"] > 100
    assert snap["sample"]["phase"] == "rearranged"

    zbytes = client.get("/dataset/export.zip").content
    with _zipfile.ZipFile(_io.BytesIO(zbytes)) as zf:
        names = set(zf.namelist())
        assert "ep_test/manifest.jsonl" in names
        assert "ep_test/samples/0001_top.depth.png" in names
        assert "ep_test/samples/0001_cloud.npz" in names
        rec = _json.loads(zf.read("ep_test/manifest.jsonl").decode().splitlines()[0])
        assert rec["cosmos_stream"]["phase"] == "rearranged" and len(rec["objects_3d"]) >= 1
    client.post("/settings", json={"model": "depth", "vlm_mode": "off", "collect_mode": "off"})


def test_scene_delta_ignores_renames_and_catches_real_changes():
    from robohack.cloud.vlm import scene_delta

    def ob(label, x, y, s=0.04):
        return {"label": label, "pos_m": [x, y, 0.02], "size_m": [s, s, s]}

    prev = {"objects": [ob("cube", 0.40, -0.20), ob("apple", 0.50, 0.00, 0.08), ob("object", 0.30, 0.10)]}
    renamed = {"objects": [ob("block", 0.403, -0.198), ob("apple", 0.50, 0.002, 0.08), ob("object", 0.30, 0.10)]}
    assert scene_delta(renamed, prev) == ("3D poses and arm joints steady since previous check.", False)
    unnamed_now = {"objects": [ob("object", 0.40, -0.20), ob("apple", 0.50, 0.0, 0.08)]}
    assert scene_delta(unnamed_now, prev)[1] is False  # lost its name, still there
    jitter = {"objects": [ob("box", 0.42, -0.20), ob("apple", 0.50, 0.0, 0.08), ob("object", 0.30, 0.10)]}
    assert scene_delta(jitter, prev)[1] is False  # 20 mm: depth-box wander, not a move
    moved = {"objects": [ob("box", 0.44, -0.20), ob("apple", 0.50, 0.0, 0.08), ob("object", 0.30, 0.10)]}
    text, changed = scene_delta(moved, prev)
    assert changed and "moved 40 mm" in text
    gone = {"objects": [ob("apple", 0.50, 0.0, 0.08)]}
    text, changed = scene_delta(gone, prev)
    assert changed and "cube gone" in text
    added = {"objects": prev["objects"] + [ob("screwdriver", 0.20, -0.30, 0.12)]}
    text, changed = scene_delta(added, prev)
    assert changed and "screwdriver appeared" in text
    assert scene_delta(prev, prev, [0.0] * 12, [0.0] * 11 + [0.1])[1] is True  # 5.7 deg joint move


def test_plan_route_plans_from_the_latest_replay_scene():
    from robohack.cloud import server
    from robohack.pose import replay

    frames, joints, _ = replay.frames(("top",), t=0.0, calib=server.CALIB)
    server._run(frames, {"arm": "left", "joints": joints, "mask_arms": False, "model": "depth", "source": "plan-test"})
    objs = client.get("/latest?source=plan-test").json()["result"]["objects"]
    r = client.post("/plan?source=plan-test", json={"object_id": objs[0]["id"]})
    assert r.status_code == 200
    p = r.json()
    assert set(p) >= {"feasible", "arm", "waypoints", "t", "q", "tcp", "arm_chains", "reasons", "warnings"}
    assert p["feasible"] or p["reasons"]
    assert client.post("/plan?source=plan-test", json={}).status_code == 400
    assert client.post("/plan?source=nothing-here", json={"object_id": 1}).status_code == 404


def test_public_latest_is_read_only_and_has_no_paths():
    from robohack.cloud import server

    before = server._active_source
    r = client.get("/public/latest?source=replay")
    assert r.status_code == 200 and server._active_source == before
    body = r.text
    assert "/home/" not in body and "settings" not in r.json() and "dataset" not in r.json()
    assert client.get("/public/latest?source=other").status_code == 404


def test_stream_reply_cut_off_by_the_token_limit_keeps_its_complete_fields():
    from robohack.cloud.vlm import parse_response

    cut = ('{"phase": "idle|human_activity|robot_motion", "summary": "Two arms by a white table with an '
           'orange cube.", "data_tags": ["cube", "table"], "arms_and_human": "Left arm: stationary, black wi')
    r = parse_response(cut, "3D steady", ["fallback"], False)
    assert r["phase"] == "idle"
    assert r["summary"] == "Two arms by a white table with an orange cube."
    assert r["data_tags"] == ["cube", "table"]
    assert r["arms_and_human"] == ""             # the cut-off field is dropped, not shown raw
    assert "{" not in r["summary"]
    whole = parse_response('{"phase": "grasping", "summary": "ok"}', "d", [], True)
    assert whole["phase"] == "grasping" and whole["summary"] == "ok"
    plain = parse_response("just words", "d", ["t"], False)
    assert plain["summary"] == "just words"


def test_public_view_swaps_model_without_touching_the_shared_result(monkeypatch):
    from robohack.cloud import server
    from robohack.pose import replay

    frames, joints, _ = replay.frames(("top",), t=0.0, calib=server.CALIB)
    server._run(frames, {"arm": "left", "joints": joints, "mask_arms": False, "model": "depth", "source": "replay"})
    monkeypatch.setitem(server._settings, "model", "gdino-sam2")   # pretend the shared model is another one
    monkeypatch.setitem(server._settings, "pose6d", "off")
    shared = server._slot("replay")["result"]
    seq = server._slot("replay")["seq"]

    r = client.get("/public/view?source=replay&model=depth")
    assert r.status_code == 200
    v = r.json()
    assert v["shared"] is False and v["result"]["model"] == "depth" and v["seq"] == seq
    assert "depth" in v["choices"]["model"]
    assert server._slot("replay")["result"] is shared and server._slot("replay")["seq"] == seq
    assert client.get("/public/view/scene3d?source=replay&model=depth").json()["seq"] == seq
    assert client.get("/public/view/top/output.jpg?source=replay&model=depth").status_code == 200
    assert client.get("/public/view?source=replay&model=sam3").status_code == 404           # not loaded
    assert client.get("/public/view?source=replay&model=depth&pose6d_mode=register").status_code == 404
    assert client.get("/public/view?source=other&model=depth").status_code == 404


def test_public_view_default_works_while_the_station_model_loads_and_failures_fall_back(monkeypatch):
    from fastapi import HTTPException

    from robohack.cloud import server
    from robohack.pose import replay

    frames, joints, _ = replay.frames(("top",), t=0.0, calib=server.CALIB)
    server._run(frames, {"arm": "left", "joints": joints, "mask_arms": False, "model": "depth", "source": "replay"})
    # the station's model is not loaded yet (e.g. right after a restart): its own view still works
    monkeypatch.setitem(server._settings, "model", "sam3")
    monkeypatch.setitem(server._settings, "pose6d", "off")
    r = client.get("/public/view?source=replay")
    assert r.status_code == 200 and r.json()["shared"] is True

    # a side run that fails shows the station's result with the reason, not an error
    server._VIEWS.clear()

    def boom(*a, **k):
        raise HTTPException(422, "no table in view")
    monkeypatch.setattr(server, "_compute", boom)
    v = client.get("/public/view?source=replay&model=depth").json()
    assert v["shared"] is True and "no table" in v["view_error"]
