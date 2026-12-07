
import os
"""P2 day 1 (2026-11-16, Ziyao: extend RoboCodeVerse to GENERAL assets; "按照你的想法，持续推进"): a held-out NON-KITCHEN
test built from PartNet-Mobility, the same way as the supplement's cabinet test (simready_partnet_cab_prep.py ->
frozen sim_audit v6 -> URDF door/drawer joints -> self-opening joints out), rolled with the paper's protocol
(jaw.py roll --one-shot, the Tab. 2 executor).

RULE (fixed 2026-11-16 20:10 UTC, before any result):
- Categories: every PartNet-Mobility category NOT among the 11 kitchen categories of the kitchen PartNet draw
  (CoffeeMachine, Dishwasher, Faucet, Kettle, KitchenPot, Microwave, Oven, Refrigerator, StorageFurniture, Toaster,
  TrashCan) that has an openable part: Table, Safe, Box, Suitcase, WashingMachine, Window, Door, Laptop, Printer, Toilet,
  Lighter, Stapler, Phone, USB, Bottle, Camera.
- Tasks: a joint is a task when PartNet's semantics.txt labels its child link with a door / drawer / lid part (door,
  rotation_door, translation_door, drawer, lid, rotation_lid, translation_lid, screen, rotation_window,
  translation_window; seat for Toilet) and the joint type is hinge or slider (slider+ screw lids, buttons, knobs,
  wheels, handles, levers excluded); then, as for every test in the paper, joints that open by themselves under
  gravity (failviz/free_open.py, frac at 5 s >= 0.5) are removed.
- Held out: every PartNet object any of our checkpoints trained on is excluded (the Tab. 2 PartNet 300 draw,
  policy/main3/partnet_300.txt, and the kitchen PartNet draw, policy/pnkitchen).
- Fronts: PartNet models face sideways (93 % of the cabinet test needed a 90 deg turn) while the paper's camera samples
  only the -y hemisphere, so each test model is turned about z so that the side showing most of its moving parts
  (asset_front_vis.py on a first export) faces the camera; the second export is the test.  Every model keeps the
  cabinet test's cleaning, real-size scaling (partnet/scale_table.json) and floor placement.

    python3 scripts/simready_p2_generic_prep.py --out <dir> [--rot <jsonl {id, rot_deg}>]
-> <dir>/{urdf/<id>/model.urdf, generic.tsv, semantics.json}
"""
import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simready_partnet_prep as PP  # noqa: E402

L = Path(os.environ.get("RCV_WORK", "work"))
CATS = ("Table", "Safe", "Box", "Suitcase", "WashingMachine", "Window", "Door", "Laptop", "Printer", "Toilet",
        "Lighter", "Stapler", "Phone", "USB", "Bottle", "Camera")
PARTS = {"door", "rotation_door", "translation_door", "drawer", "lid", "rotation_lid", "translation_lid", "screen",
         "rotation_window", "translation_window"}
TOILET_EXTRA = {"seat"}


def held_out_ids() -> set:
    """PartNet ids our checkpoints trained on: the Tab. 2 draw and the kitchen draw."""
    ids = set()
    runs = {}
    for f in (os.environ.get("RCV_DATA", "data") + "/partnet_audit/audit.jsonl",):
        for line in open(f):
            r = json.loads(line)
            for m in (r.get("modes") or {}).values():
                x = (m.get("report") or {}).get("model_xml")
                if x:
                    runs[str(Path(x).parent)] = Path(r["run"]).name
    for p in (L / "policy/main3/partnet_300.txt").read_text().split():
        if p in runs:
            ids.add(runs[p])
        else:
            m = re.search(r"/(\d+)(/|$)", p)
            if m:
                ids.add(m.group(1))
    # the kitchen draw (all of its 771 candidates; its categories are kitchen ones, so this never removes a generic id)
    for line in open(L / "policy/pnkitchen/candidates.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and p[2].isdigit():
            ids.add(p[2])
    return ids


def task_joints(d: Path, cat: str) -> dict:
    """URDF joint name -> PartNet part, for the joints this rule counts as tasks."""
    sem = {}
    s = d / "semantics.txt"
    if s.is_file():
        for line in s.read_text().splitlines():
            p = line.split()
            if len(p) >= 3:
                sem[p[0]] = (p[1], p[2])
    ok = PARTS | (TOILET_EXTRA if cat == "Toilet" else set())
    out = {}
    for j in ET.parse(d / "mobility.urdf").getroot().iter("joint"):
        child = j.find("child").get("link")
        kind, part = sem.get(child, ("", ""))
        if kind in ("hinge", "slider") and part in ok and j.get("type") in ("revolute", "prismatic", "continuous"):
            out[j.get("name")] = part
    return out


def matrix_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -R[2][0])))
    if abs(math.cos(p)) > 1e-6:
        r, y = math.atan2(R[2][1], R[2][2]), math.atan2(R[1][0], R[0][0])
    else:
        r, y = math.atan2(-R[1][2], R[1][1]), 0.0
    return r, p, y


def turn(root, yaw_deg: float):
    """Turn the whole model about the world z axis (the root fixed joint base -> link_0)."""
    import numpy as np

    if not yaw_deg:
        return
    names = {j.find("child").get("link") for j in root.iter("joint")}
    base = next(l.get("name") for l in root.iter("link") if l.get("name") not in names)
    rj = next(j for j in root.iter("joint") if j.find("parent").get("link") == base and j.get("type") == "fixed")
    o = rj.find("origin")
    if o is None:
        o = ET.SubElement(rj, "origin")
    a = math.radians(yaw_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    R = Rz @ PP.rpy_matrix(*[float(v) for v in (o.get("rpy") or "0 0 0").split()])
    xyz = Rz @ np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()])
    o.set("rpy", " ".join(f"{v:.9g}" for v in matrix_rpy(R)))
    o.set("xyz", " ".join(f"{v:.6g}" for v in xyz))


def one(args):
    d, out_dir, yaw = args
    table = json.loads((PP.O / "scale_table.json").read_text())
    cat = json.loads((d / "meta.json").read_text())["model_cat"]
    root = ET.parse(d / "mobility.urdf").getroot()
    dropped = 0
    for link in root.iter("link"):
        for tag in ("visual", "collision"):
            for el in list(link.findall(tag)):
                mesh = el.find("geometry/mesh")
                if mesh is None:
                    continue
                f = (d / mesh.get("filename")).resolve()
                c, n = PP.clean(f, out_dir / "meshes" / d.name / f.name)
                dropped += n
                if c is None:
                    link.remove(el)
                else:
                    mesh.set("filename", str(c))
    PP.scale_and_place(root, d, table[cat])
    turn(root, yaw)
    out = out_dir / "urdf" / d.name / "model.urdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out)
    return (f"pnm_{re.sub(r'[^a-z0-9]+', '_', cat.lower())}\tpartnet\t{d.name}\t{out}\n", dropped, d.name,
            {"cat": cat, "joints": task_joints(d, cat), "yaw": yaw})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rot", type=Path, default=None)
    a = ap.parse_args()
    rot = {}
    if a.rot:
        rot = {str(r["id"]): float(r["rot_deg"]) for r in map(json.loads, open(a.rot))}
    excl = held_out_ids()
    dirs = []
    for m in sorted(PP.D.glob("*/meta.json"), key=lambda p: int(p.parent.name)):
        cat = json.loads(m.read_text())["model_cat"]
        if cat in CATS and m.parent.name not in excl and task_joints(m.parent, cat):
            if a.rot and m.parent.name not in rot:
                continue          # second pass: only the models the first pass exported and turned
            dirs.append(m.parent)
    (a.out / "urdf").mkdir(parents=True, exist_ok=True)
    rows, dropped, sem = [], 0, {}
    with ProcessPoolExecutor(8) as ex:
        for r, n, i, s in ex.map(one, [(d, a.out, rot.get(d.name, 0.0)) for d in dirs], chunksize=2):
            rows.append(r)
            dropped += n
            sem[i] = s
    (a.out / "generic.tsv").write_text("".join(rows))
    (a.out / "semantics.json").write_text(json.dumps(sem, indent=0))
    print(f"{len(rows)} generic models ({len(excl)} training ids excluded); dropped {dropped} degenerate mesh pieces")


if __name__ == "__main__":
    main()
