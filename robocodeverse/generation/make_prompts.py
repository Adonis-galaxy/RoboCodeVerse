"""Write a large prompt battery for scale generation (same format as eval/bench/prompts/simready_v1.yaml).

Per category, Gemini writes N distinct products a robot would manipulate: different styles, sizes, mechanisms and
part counts, phrased the way a user types them (handles mostly NOT mentioned), each with must_have lines that
state every motion with a quantity.  Categories follow PartNet-Mobility's articulated ones.

    PYTHONPATH=<frozen harness> python simready_make_prompts.py --out <yaml> [--per 5]
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

CATEGORIES = {
    "storage": ["drawer cabinet", "wardrobe", "bookcase with doors", "sideboard", "filing cabinet", "nightstand",
                "medicine cabinet", "tv stand with doors"],
    "kitchen": ["refrigerator", "microwave oven", "wall oven", "dishwasher", "toaster", "coffee machine",
                "kettle", "cooking pot with lid", "rice cooker", "bread box", "kitchen faucet"],
    "appliance": ["washing machine", "clothes dryer", "printer", "laptop", "desk fan", "desk lamp"],
    "container": ["trash can with lid", "pedal bin", "storage box with lid", "suitcase", "toolbox", "jewelry box",
                  "lunch box", "cooler box"],
    "building": ["interior door", "casement window", "sliding window", "toilet", "safe", "mailbox", "gate"],
    "small": ["stapler", "scissors", "pliers", "folding chair", "eyeglasses", "phone stand", "dispenser"],
}

SYSTEM = """You write prompts for a system that generates articulated 3D objects for ROBOT SIMULATION.  For the
given product type, write the requested number of DIFFERENT real products of that type: vary style, size,
number of moving parts and mechanism (hinged vs sliding, single vs double doors, top vs front loading, etc.).
Each prompt reads the way a user types it, one sentence, and usually does NOT mention handles.  must_have: 3-5
short lines; one line with the overall size in metres; every moving part with its motion stated with a
quantity (hinge side and opening angle in degrees, or slide direction and travel in metres); one clearance
line when parts could collide.  Only things a real product of this kind has.  JSON only."""


class Item(BaseModel):
    prompt: str
    must_have: list[str] = Field(min_length=3, max_length=6)
    tier: str = Field(description="medium or hard")


class Items(BaseModel):
    items: list[Item]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--model", default="gemini:gemini-3.1-pro-preview")
    ap.add_argument("--categories", type=Path, default=None,
                    help="JSON {group: {slug: product type}} replacing the built-in list (scale v2: Articraft-10K types)")
    ap.add_argument("--id-prefix", default="sc")
    args = ap.parse_args()
    import json
    cats = json.loads(args.categories.read_text()) if args.categories else \
        {g: {re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_"): c for c in cs} for g, cs in CATEGORIES.items()}
    from codeverse3d.models import get_chat_model
    from codeverse3d.models.schema_utils import ask_structured

    jobs = [(group, cat) for group, cs in cats.items() for cat in cs.values()]
    slug_of = {cat: slug for cs in cats.values() for slug, cat in cs.items()}

    def one(job):
        group, cat = job
        for model in (args.model, "gemini:gemini-3.7-flash"):
            v, _u, _e = ask_structured(get_chat_model(model), Items, system=SYSTEM,
                                       text=f"PRODUCT TYPE: {cat}\nNUMBER OF PRODUCTS: {args.per}", temperature=0.7,
                                       label="make_prompts")
            if v is not None:
                return group, cat, v.items[:args.per]
        return group, cat, []

    prompts = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for group, cat, items in ex.map(one, jobs):
            slug = slug_of[cat]
            for i, it in enumerate(items):
                prompts.append({"id": f"{args.id_prefix}_{slug}_{i + 1}", "tier": it.tier if it.tier in ("medium", "hard") else "medium",
                                "category": group, "product": cat, "prompt": it.prompt.strip(),
                                "must_have": [m.strip() for m in it.must_have]})
    doc = {"name": args.out.stem, "track": "articulated_object", "language": "urdf_blender",
           "description": f"{len(prompts)} articulated products for scale generation ({len(jobs)} product types x "
                          f"{args.per}), written by {args.model}; split train/test by product type, never by prompt.",
           "prompts": prompts}
    args.out.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=110))
    print(f"{len(prompts)} prompts over {len(jobs)} product types -> {args.out}")


if __name__ == "__main__":
    main()
