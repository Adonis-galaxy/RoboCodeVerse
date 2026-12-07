"""An operation spec per asset that does not come from the generator: how a person operates each joint of a real
product of this kind (the action, and which other joints must be opened first).

Evaluator v6 opens the ``first_open`` joints before testing a part (the portfolio's ``declared`` method), for every
arm alike — a run's own declaration (physics.json) is the generator's claim and is not trusted for scoring.

    python -m bench.op_spec <audit dir>... --out <dir> [--model gemini:gemini-3.1-pro-preview]
        [--fallback-model gemini:gemini-3.7-flash] [--workers 12]
writes <dir>/<sha1(run)[:16]>.json  ({"run", "joints": {name: {"action", "first_open": [...]}}})
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[2] / "harness", _HERE.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SYSTEM = """You know how people operate real consumer products.  For a 3D model of a product you get its moving
joints (name, type, the part it moves, the part it hangs on).  For EACH joint say how a person operates it on the
real product and which OTHER joints of this model must be opened first to reach or free it (the oven door before
the rack behind it, the lid before the tray under it).  Use only joint names from the list.  JSON only."""


class JointSpec(BaseModel):
    joint: str
    action: Literal["pull", "push", "lift", "twist", "press", "slide", "none"] = "pull"
    first_open: list[str] = Field(default_factory=list)


class OpSpec(BaseModel):
    joints: list[JointSpec] = Field(default_factory=list)


def key(run: str) -> str:
    return hashlib.sha1(str(Path(run).resolve()).encode()).hexdigest()[:16] + ".json"


def joints_text(urdf: Path) -> list[str]:
    import xml.etree.ElementTree as ET

    out = []
    for j in ET.parse(urdf).getroot().iter("joint"):
        if j.get("type") in ("revolute", "prismatic", "continuous"):
            ch = j.find("child").get("link") if j.find("child") is not None else "?"
            pa = j.find("parent").get("link") if j.find("parent") is not None else "?"
            out.append(f"- {j.get('name')}: {j.get('type')}, moves '{ch}', on '{pa}'")
    return out


def one(row: dict, out: Path, model_id: str, fallback_id: str = "gemini:gemini-3.7-flash") -> str:
    from codeverse3d.models import get_chat_model
    from codeverse3d.models.schema_utils import ask_structured

    f = out / key(row["run"])
    if f.is_file():
        return "cached"
    run = Path(row["run"])
    urdf = next((u for u in (run / "deliverable/robot.urdf", run / "robot.urdf", run / "eval/artifacts/robot.urdf")
                 if u.is_file()), None)
    if urdf is None:
        return "no urdf"
    plan = run / "plan.json"
    what = row.get("slug", run.name)
    if plan.is_file():
        p = json.loads(plan.read_text())
        p = p.get("plan", p)
        what = f"{p.get('object_name', what)}: {p.get('summary', '')}"
    lines = joints_text(urdf)
    if not lines:
        f.write_text(json.dumps({"run": row["run"], "joints": {}}))
        return "no joints"
    spec, err = None, ""
    for mid in (model_id, fallback_id):          # Flash when the Pro quota is spent
        spec, _u, err = ask_structured(get_chat_model(mid), OpSpec, system=SYSTEM,
                                       text=f"PRODUCT: {what}\n\nJOINTS:\n" + "\n".join(lines), temperature=0.0,
                                       label="op_spec")
        if spec is not None:
            break
    if spec is None:
        return f"failed: {err[:120]}"
    names = {ln.split(":")[0][2:] for ln in lines}
    f.write_text(json.dumps({"run": row["run"], "joints": {
        s.joint: {"action": s.action, "first_open": [x for x in s.first_open if x in names and x != s.joint]}
        for s in spec.joints if s.joint in names}}, indent=1))
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audits", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gemini:gemini-3.1-pro-preview")
    ap.add_argument("--fallback-model", default="gemini:gemini-3.7-flash", help="tried when --model fails")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for a in args.audits:
        f = a / "audit.jsonl"
        for line in f.read_text().splitlines() if f.is_file() else []:
            r = json.loads(line)
            rows[r["run"]] = r
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(lambda r: one(r, args.out, args.model, args.fallback_model), rows.values()))
    import collections

    print(collections.Counter(x.split(":")[0] for x in res))


if __name__ == "__main__":
    main()
