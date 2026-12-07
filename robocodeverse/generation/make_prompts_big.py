"""Write the big kitchen battery for the log-scale curve (2026-10-20, Ziyao: "scaling 要在 log scale 上做，10、100、1000、
10000"): the same writer and system prompt as simready_make_prompts.py (Gemini writes products from the product-type
NAME only, never from RoboCasa's models), but in batches of 10 per call with every prompt already written for that type
shown back as "do not repeat", so a type can hold ~130 distinct products.  Types = the 40 of simready_kitchen_v1 plus 40
more (docs/simready/next/kitchen_big/categories.json); the v1 prompts count as already written.

Output order is round-robin over types, so every prefix of the battery covers the types evenly; the battery is cut into
nested batches by --cuts (e.g. 600,2600 -> b1 = first 600, b2 = next 2000, b3 = the rest), each its own yaml, so v1 + b1
= 1,000 assets, + b2 = 3,000, + b3 = 10,000.  Resumable (progress JSON next to the outputs).

    PYTHONPATH=<frozen harness> python simready_make_prompts_big.py --categories <json> --have <v1 yaml> --per 120 \
        --out-prefix <dir>/simready_kitchen_big --cuts 600,2600
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from make_prompts import SYSTEM

MORE = """\n\nALREADY WRITTEN for this product type (write DIFFERENT products: do not repeat or closely paraphrase any of
these; change style, size, number of doors/drawers/lids, mechanism, or use case):\n"""


class Item(BaseModel):
    prompt: str
    must_have: list[str] = Field(min_length=3, max_length=6)
    tier: str = Field(description="medium or hard")


class Items(BaseModel):
    items: list[Item]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", type=Path, required=True)
    ap.add_argument("--have", type=Path, required=True, help="existing battery whose prompts count as already written")
    ap.add_argument("--per", type=int, default=120, help="NEW prompts per product type")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--model", default="gemini:gemini-4-argon")
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--cuts", default="600,2600")
    ap.add_argument("--id-prefix", default="kb")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    from codeverse3d.models import get_chat_model
    from codeverse3d.models.schema_utils import ask_structured

    cats = json.loads(args.categories.read_text())
    types = [(g, slug, name) for g, cs in cats.items() for slug, name in cs.items()]
    have = yaml.safe_load(args.have.read_text())["prompts"]
    prog_f = args.out_prefix.parent / (args.out_prefix.name + "_progress.json")
    prog = json.loads(prog_f.read_text()) if prog_f.is_file() else {}
    lock = threading.Lock()

    def one(t):
        g, slug, name = t
        old = [p["prompt"] for p in have if p.get("product") == name]
        mine = prog.get(slug, [])
        seen = {norm(x) for x in old} | {norm(x["prompt"]) for x in mine}
        fails = 0
        while len(mine) < args.per and fails < 6:
            ask = min(args.batch, args.per - len(mine))
            shown = old + [x["prompt"] for x in mine]
            text = f"PRODUCT TYPE: {name}\nNUMBER OF PRODUCTS: {ask}" + (MORE + "\n".join(f"- {x}" for x in shown) if shown else "")
            v = None
            for model in (args.model, "gemini:gemini-3.7-flash"):
                v, _u, _e = ask_structured(get_chat_model(model), Items, system=SYSTEM, text=text, temperature=0.9,
                                           label="make_prompts_big")
                if v is not None:
                    break
            new = []
            for it in (v.items if v else []):
                k = norm(it.prompt)
                if k and k not in seen:
                    seen.add(k)
                    new.append({"prompt": it.prompt.strip(), "must_have": [m.strip() for m in it.must_have],
                                "tier": it.tier if it.tier in ("medium", "hard") else "medium"})
            fails = fails + 1 if not new else 0
            mine = mine + new[:args.per - len(mine)]
            with lock:
                prog[slug] = mine
                prog_f.write_text(json.dumps(prog))
        print(f"{slug}: {len(mine)} / {args.per}", flush=True)
        return slug

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(one, types))
    rows = []
    for i in range(args.per):                                  # round-robin: every prefix spreads over the types
        for g, slug, name in types:
            items = prog.get(slug, [])
            if i < len(items):
                it = items[i]
                rows.append({"id": f"{args.id_prefix}_{slug}_{i + 1}", "tier": it["tier"], "category": g, "product": name,
                             "prompt": it["prompt"], "must_have": it["must_have"]})
    cuts = [0] + [int(c) for c in args.cuts.split(",") if c] + [len(rows)]
    for b, (lo, hi) in enumerate(zip(cuts, cuts[1:]), start=1):
        out = args.out_prefix.parent / f"{args.out_prefix.name}_b{b}.yaml"
        doc = {"name": out.stem, "track": "articulated_object", "language": "urdf_blender",
               "description": f"kitchen log-scale batch {b}: prompts {lo + 1}-{hi} of {len(rows)} ({len(types)} product types, "
                              f"round-robin), written by {args.model} from type names only; nested after simready_kitchen_v1.",
               "prompts": rows[lo:hi]}
        out.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=110))
        print(f"batch {b}: {hi - lo} prompts -> {out}")


if __name__ == "__main__":
    main()
