"""Number macros of the arXiv version (2026-12-03 protocol), computed from the policy roll files at build time.

    imported by tools/make_numbers.py (emit(macro)); standalone: python3 tools/release_numbers.py   (prints a check table)

Protocol (Ziyao 12-02/12-03): default executor; each test is restricted to its ORACLE-PERFORMABLE set, the tasks that the
oracle executor (planner grasps, true motion) opens.
  general test: 531 PartNet-Mobility tasks outside the kitchen categories, laptop rows replaced by the corrected laptop tasks
                (open from the folded screen); same files and merge as scripts/release_r1/analysis/r1_performable_v3.py.
  kitchen test: the held-out RoboCasa tasks; same files as scripts/release_r1/analysis/ktest_performable.py, but restricted
                to the paper's VALID tasks (policy/main3/test_tasks_valid.jsonl: the 53 tasks whose joint opens by itself under
                gravity are removed, because doing nothing passes them).  ktest_performable.py starts from all 453 tasks, so its
                296-task set holds 17 self-opening tasks (arms pass 61-86 % of them); without them 279 tasks remain
                (arXiv step 2026-12-03; both versions in docs/simready/next/measure/ARXIV_KTEST_VALID_20261203.md).
Bootstrap: over fixtures, task values averaged over seeds, 10,000 resamples, numpy default_rng(0), as in both scripts, so
every value here equals the one in docs/simready/next/measure/R1_PERFORMABLE_SET_20261202.md (v3) and
R4_ZEROSHOT_JAW_20261203.md; check() asserts that for the values both files print.  No fitted curves (Ziyao 12-03).
"""
from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path

import numpy as np

L = Path(__file__).resolve().parents[2]
P = Path(os.environ.get("RCV_ROLLS", L / "results/policy_rolls"))
M = L / "results/measure"   # check() only: the two measure tables are not shipped; see results/README.md


def _load(f) -> dict:
    out = {}
    for ln in open(f):
        r = json.loads(ln)
        out[(r["pkg"], r["joint"])] = r["ok"]
    return out


def _load_keys(f) -> list:
    return [(r["pkg"], r["joint"]) for r in map(json.loads, open(f))]


def _fix(pkg: str) -> str:
    return pkg.rsplit("/", 1)[0]


def _merged(base, lap):
    if not os.path.exists(lap):
        return None
    r = _load(base)
    r.update(_load(lap))
    return r


# ------------------------------------------------------------------ general test (generic assets, PartNet-Mobility tasks)
G_ARMS = {  # macro stem -> roll-file arm name; the 10k* point (4x steps) is target10000x4
    "Ten": "target10", "Hundred": "target100", "ThreeHundred": "target300", "Thousand": "target1000",
    "ThreeThousand": "target3000", "TenThousand": "target10000", "TenThousandX": "target10000x4",
    "ArtTest": "arttest300", "ArtAll": "arttestall", "Partnet": "partnet300", "KitchenTen": "kitchen10k",
    "ArtAllCat": "articraft300", "Generic": "generic300", "KitchenThreeHundred": "kitchen300",
}


def general():
    orc = _merged(P / "p2generic/test_oracle_v2.jsonl", P / "p2generic_laptopfix/test_oracle_off.jsonl")
    S = sorted(k for k, v in orc.items() if v)
    T, per = {}, {}
    for stem, a in G_ARMS.items():
        rs = []
        for s in range(3):
            b = P / f"p2generic/test_{a}_s{s}_v2.jsonl"
            if not b.exists():
                continue
            r = _merged(b, P / f"p2generic_laptopfix/test_{a}_s{s}_off.jsonl")
            if r is None:
                raise SystemExit(f"release_numbers: laptop-fix roll missing for {a} s{s}")
            rs.append(r)
        if not rs:
            raise SystemExit(f"release_numbers: no rolls for general arm {a}")
        per[stem] = [100 * np.mean([r[k] for k in S]) for r in rs]
        T[stem] = {k: np.mean([r[k] for r in rs]) for k in S}
    return dict(S=S, n_all=len(orc), T=T, per=per)


# ------------------------------------------------------------------ kitchen test (kitchen assets, held-out RoboCasa fixtures)
K_ARMS = {
    "Ten": "kscale_wide/test_kitchen_mix_10rs_w4_s{}.jsonl", "Thirty": "kscale_wide/test_kitchen_mix_30rs_w4_s{}.jsonl",
    "Hundred": "kscale_wide/test_kitchen_mix_100rs_w4_s{}.jsonl", "ThreeHundred": "kscale_wide/test_kitchen_mix_300rs_w4_s{}.jsonl",
    "Thousand": "kscale_wide/test_kitchen_mix_1000rs_w4_s{}.jsonl", "ThreeThousand": "kscale_wide/test_kitchen_mix_3000rs_w4_s{}.jsonl",
    "TenThousand": "kscale_wide/test_kitchen_mix_10000_w4_s{}.jsonl",
    "ArtKitchen": "artkitchen/test_ak300_s{}.jsonl", "ArtAll": "libfair/test_lf_articraft300_s{}.jsonl",
    "PnKitchen": "pnkitchen/test_pk300_s{}.jsonl", "PnAll": "libfair/test_lf_partnet300_s{}.jsonl",
    "Generic": "libfair/test_lf_generic300_s{}.jsonl",
    # RoboCasa's own fixtures outside the test (186 usable): libfair/lf_native has the library arms' exact recipe (width 4, pose head,
    # 156,300 steps, --target-channel; launch_lf_native_s*.sh) and is the native row of the CVPR Tab. 2.  p2tnativew4 (our server,
    # rel_r1_nativew4) re-trains the same 186-fixture list; it is reported as a replicate when it lands, not in the text.
    "Native": "libfair/test_lf_native_s{}.jsonl",
    "NativeRerun": "ktest_perf/test_nativew4_s{}.jsonl",
    # 10k* (4x steps, as on the general test): the same 9,955-asset list as TenThousand (kscale_final/kitchen_mix_10000.npz.txt =
    # p2big/p2big_kitchen10000.npz.txt, same md5), same recipe and seed 0, 625,200 steps (scripts/release_r1/r1_kitchenx4.sh, our server;
    # its roll writes ktest_perf/test_kitchen10kx4_s0.jsonl).  \tbd until that roll exists; scripts/release_arxiv/insert_kitchen10kx.py
    # puts it into the text.
    "TenThousandX": "ktest_perf/test_kitchen10kx4_s{}.jsonl",
}


def kitchen(valid_only: bool = True):
    orc = _load(P / "ktest_perf/test_oracle_off.jsonl")
    if valid_only:
        valid = set(_load_keys(P / "main3/test_tasks_valid.jsonl"))
        orc = {k: v for k, v in orc.items() if k in valid}
    S = sorted(k for k, v in orc.items() if v)
    T, per = {}, {}
    for stem, pat in K_ARMS.items():
        fs = [P / pat.format(s) for s in range(3) if (P / pat.format(s)).exists()]
        if not fs:
            continue
        rs = [_load(f) for f in fs]
        per[stem] = [100 * np.mean([r.get(k, False) for k in S]) for r in rs]
        T[stem] = {k: np.mean([r.get(k, False) for r in rs]) for k in S}
    return dict(S=S, n_all=len(orc), T=T, per=per)


def diff(d, a, b):
    """Estimate and 95 % CI (fixture bootstrap) of a minus b, in points."""
    byf = collections.defaultdict(list)
    for k in d["S"]:
        byf[_fix(k[0])].append(d["T"][a][k] - d["T"][b][k])
    F = list(byf)
    sm = np.array([sum(byf[f]) for f in F])
    c = np.array([len(byf[f]) for f in F])
    idx = np.random.default_rng(0).integers(0, len(F), (10000, len(F)))
    bs = sm[idx].sum(1) / c[idx].sum(1)
    return 100 * sm.sum() / c.sum(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def _f(x: float) -> str:
    return f"{x:.1f}"


def _s(x: float) -> str:  # signed, for a difference written as "+9.6" in text
    return ("+" if round(x, 1) >= 0 else "$-$") + f"{abs(x):.1f}"


G_DIFFS = {  # macro stem -> (a, b)
    "XArtAll": ("TenThousandX", "ArtAll"), "XThreeThousand": ("TenThousandX", "ThreeThousand"),
    "XThreeHundred": ("TenThousandX", "ThreeHundred"), "XTenThousand": ("TenThousandX", "TenThousand"),
    "TenKThreeHundred": ("TenThousand", "ThreeHundred"),   # the steps above 300 combined, at the common budget (Sec. 4.3)
    "ThreeHundredArtTest": ("ThreeHundred", "ArtTest"), "ThreeHundredPartnet": ("ThreeHundred", "Partnet"),
    "ArtAllArtTest": ("ArtAll", "ArtTest"), "TenThousandArtAll": ("TenThousand", "ArtAll"),
    "ThreeThousandArtAll": ("ThreeThousand", "ArtAll"),
    "ThreeHundredArtAllCat": ("ThreeHundred", "ArtAllCat"), "ThreeHundredGeneric": ("ThreeHundred", "Generic"),
    "ThreeHundredKitchen": ("ThreeHundred", "KitchenThreeHundred"),
    "StepHundred": ("Hundred", "Ten"), "StepThreeHundred": ("ThreeHundred", "Hundred"),
    "StepThousand": ("Thousand", "ThreeHundred"), "StepThreeThousand": ("ThreeThousand", "Thousand"),
    "StepTenThousand": ("TenThousand", "ThreeThousand"),
}
K_DIFFS = {
    "ArtKitchen": ("ThreeHundred", "ArtKitchen"), "PnKitchen": ("ThreeHundred", "PnKitchen"),
    "ArtAll": ("ThreeHundred", "ArtAll"), "PnAll": ("ThreeHundred", "PnAll"), "Generic": ("ThreeHundred", "Generic"),
    "TenKArtKitchen": ("TenThousand", "ArtKitchen"), "TenKPnKitchen": ("TenThousand", "PnKitchen"),
    "TenKThreeHundred": ("TenThousand", "ThreeHundred"), "TenKThreeThousand": ("TenThousand", "ThreeThousand"),
    "StepThirty": ("Thirty", "Ten"), "StepHundred": ("Hundred", "Thirty"), "StepThreeHundred": ("ThreeHundred", "Hundred"),
    "StepThousand": ("Thousand", "ThreeHundred"), "StepThreeThousand": ("ThreeThousand", "Thousand"),
    "StepTenThousand": ("TenThousand", "ThreeThousand"),
    "Native": ("ThreeHundred", "Native"), "TenKNative": ("TenThousand", "Native"),
    "PnFilter": ("PnKitchen", "PnAll"), "ArtFilter": ("ArtKitchen", "ArtAll"),
    "XTenThousand": ("TenThousandX", "TenThousand"), "XThreeHundred": ("TenThousandX", "ThreeHundred"),
    "XThreeThousand": ("TenThousandX", "ThreeThousand"), "XArtKitchen": ("TenThousandX", "ArtKitchen"),
    "XPnKitchen": ("TenThousandX", "PnKitchen"), "XNative": ("TenThousandX", "Native"),
}


# ------------------------------------------------------------------ all categories: both tests pooled (Ziyao 12-04 20:10)
# Each test keeps its own policy (kitchen assets for the kitchen test, generic assets for the general test); the pooled value is
# the task-weighted success over all kitchen + general tasks.  CIs: stratified fixture bootstrap (resample fixtures within each test).
A_PAIRS = {  # macro stem -> (kitchen arm, general arm)
    "Ten": ("Ten", "Ten"), "Hundred": ("Hundred", "Hundred"), "ThreeHundred": ("ThreeHundred", "ThreeHundred"),
    "Thousand": ("Thousand", "Thousand"), "ThreeThousand": ("ThreeThousand", "ThreeThousand"),
    "TenThousand": ("TenThousand", "TenThousand"), "Art": ("ArtKitchen", "ArtTest"), "Pn": ("PnKitchen", "Partnet"),
}
A_DIFFS = {"ThreeHundredArt": ("ThreeHundred", "Art"), "ThreeHundredPn": ("ThreeHundred", "Pn"),
           "TenThousandArt": ("TenThousand", "Art"), "TenThousandPn": ("TenThousand", "Pn"),
           "TenThousandThreeHundred": ("TenThousand", "ThreeHundred"), "TenThousandTen": ("TenThousand", "Ten")}


def _strata(k, g, stem):
    ka, ga = A_PAIRS[stem]
    out = []
    for d, a in ((k, ka), (g, ga)):
        byf = collections.defaultdict(list)
        for t in d["S"]:
            byf[_fix(t[0])].append(d["T"][a][t])
        out.append(byf)
    return out


def pooled_level(k, g, stem) -> float:
    st = _strata(k, g, stem)
    return 100 * sum(sum(v) for x in st for v in x.values()) / sum(len(v) for x in st for v in x.values())


def pooled_x(k, g):
    """Pooled 10,000* (four times the training steps, one seed per test): (kTasks * k10k* + gTasks * g10k*) / aTasks, or None
    while the kitchen 10,000* roll does not exist (Ziyao 12-04 23:10: Fig. 1 draws it by itself once it lands)."""
    if "TenThousandX" not in k["per"] or "TenThousandX" not in g["per"]:
        return None
    nk, ng = len(k["S"]), len(g["S"])
    return (nk * np.mean(k["per"]["TenThousandX"]) + ng * np.mean(g["per"]["TenThousandX"])) / (nk + ng)


def pooled_diff(k, g, a, b):
    sa, sb = _strata(k, g, a), _strata(k, g, b)
    rng = np.random.default_rng(0)
    num, den = 0, 0
    est_n = sum(sum(sa[i][f]) - sum(sb[i][f]) for i in range(2) for f in sa[i])
    est_d = sum(len(sa[i][f]) for i in range(2) for f in sa[i])
    for i in range(2):
        F = list(sa[i])
        sm = np.array([sum(sa[i][f]) - sum(sb[i][f]) for f in F])
        c = np.array([len(sa[i][f]) for f in F])
        idx = rng.integers(0, len(F), (10000, len(F)))
        num, den = num + sm[idx].sum(1), den + c[idx].sum(1)
    bs = num / den
    return 100 * est_n / est_d, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def emit(macro) -> dict:
    """Emit every arXiv-protocol macro through make_numbers.macro; returns the computed tables for check()."""
    g, k = general(), kitchen()
    gs = "policy/p2generic{,_laptopfix}/test_*.jsonl (oracle-performable, default executor; tools/release_numbers.py)"
    ks = "policy/{kscale_wide,artkitchen,pnkitchen,libfair,ktest_perf}/test_*.jsonl (oracle-performable; tools/release_numbers.py)"
    macro("gTasks", len(g["S"]), gs)
    macro("gFixtures", len({_fix(x[0]) for x in g["S"]}), gs)
    macro("gTasksAll", g["n_all"], gs)
    cat = {(t["pkg"], t["joint"]): t["cat"] for f in ("p2generic/test_tasks_v2.jsonl", "p2generic/test_tasks_v3_laptop.jsonl")
           for t in map(json.loads, open(P / f))}
    macro("gTableTasks", sum(cat[x] == "Table" for x in g["S"]), gs + "; categories from policy/p2generic/test_tasks_v{2,3_laptop}.jsonl")
    for stem, v in g["per"].items():
        macro(f"g{stem}", _f(np.mean(v)), gs)
        macro(f"gSd{stem}", _f(np.std(v, ddof=1)) if len(v) > 1 else "0.0", gs)
        macro(f"gSeeds{stem}", len(v), gs)
        macro(f"gSeedsWord{stem}", ("one", "two", "three")[len(v) - 1], gs)   # counts under ten in words in running text
    for stem, (a, b) in G_DIFFS.items():
        e, lo, hi = diff(g, a, b)
        macro(f"gD{stem}Abs", _f(abs(e)), gs)
        macro(f"gD{stem}", _s(e), gs)
        macro(f"gD{stem}Lo", _s(lo), gs)
        macro(f"gD{stem}Hi", _s(hi), gs)
    usable = sum(1 for _ in open(P / "p2arttestall/arttestall.npz.txt"))
    records = sum(1 for _ in open(P / "p2arttestall/arttestall.txt"))
    macro("gArtAllUsable", f"{usable:,}".replace(",", "{,}"), "policy/p2arttestall/arttestall.npz.txt (assets that yield training data)")
    macro("gArtAllRecords", f"{records:,}".replace(",", "{,}"), "policy/p2arttestall/arttestall.txt (all Articraft records of the test categories)")
    for stem, f in (("ThreeHundred", "p2t/p2t_target300.npz.txt"), ("ArtTest", "p2t/p2t_arttest300.npz.txt")):
        macro(f"gUsable{stem}", sum(1 for _ in open(P / f)), f"policy/{f} (assets that yield training data)")

    macro("kTasks", len(k["S"]), ks)
    macro("kFixtures", len({_fix(x[0]) for x in k["S"]}), ks)
    macro("kTasksAll", k["n_all"], ks)
    for stem in K_ARMS:
        if stem not in k["per"]:
            macro(f"k{stem}", r"\tbd", ks + " (missing)")
            macro(f"kSd{stem}", r"\tbd", ks + " (missing)")
            macro(f"kSeeds{stem}", r"\tbd", ks + " (missing)")
            macro(f"kSeedsWord{stem}", r"\tbd", ks + " (missing)")
            continue
        v = k["per"][stem]
        macro(f"k{stem}", _f(np.mean(v)), ks)
        macro(f"kSd{stem}", _f(np.std(v, ddof=1)) if len(v) > 1 else "0.0", ks)
        macro(f"kSeeds{stem}", len(v), ks)
        macro(f"kSeedsWord{stem}", ("one", "two", "three")[len(v) - 1], ks)
    for stem, (a, b) in K_DIFFS.items():
        if a not in k["T"] or b not in k["T"]:
            for suf in ("", "Lo", "Hi", "Abs"):
                macro(f"kD{stem}{suf}", r"\tbd", ks + " (missing)")
            continue
        e, lo, hi = diff(k, a, b)
        macro(f"kD{stem}Abs", _f(abs(e)), ks)
        macro(f"kD{stem}", _s(e), ks)
        macro(f"kD{stem}Lo", _s(lo), ks)
        macro(f"kD{stem}Hi", _s(hi), ks)
    a_s = "both tests pooled, task-weighted (tools/release_numbers.py pooled_level / pooled_diff; stratified fixture bootstrap)"
    macro("aTasks", len(k["S"]) + len(g["S"]), a_s)
    for stem, (ka, ga) in A_PAIRS.items():
        ok = ka in k["T"] and ga in g["T"]
        macro(f"a{stem}", _f(pooled_level(k, g, stem)) if ok else r"\tbd", a_s)
    if pooled_x(k, g) is not None:                       # defined only once \kTenThousandX is a number (teaser caption tests it)
        macro("aTenThousandX", _f(pooled_x(k, g)), a_s + "; 10,000* = (kTasks*kTenThousandX + gTasks*gTenThousandX)/aTasks")
    for stem, (a, b) in A_DIFFS.items():
        e, lo, hi = pooled_diff(k, g, a, b)
        macro(f"aD{stem}Abs", _f(abs(e)), a_s)
        macro(f"aD{stem}", _s(e), a_s)
        macro(f"aD{stem}Lo", _s(lo), a_s)
        macro(f"aD{stem}Hi", _s(hi), a_s)
    return dict(g=g, k=k)


def check(tabs) -> None:
    """Assert that the per-arm means equal the measure files' tables (catches drift between the two code paths); the kitchen
    table of R4_ZEROSHOT_JAW_20261203.md is the all-453 version, so it is checked against kitchen(valid_only=False)."""
    g, k = tabs["g"], kitchen(valid_only=False)
    t = (M / "R1_PERFORMABLE_SET_20261202.md").read_text()
    sec = t[t.index("### Refresh 2026-12-03 13:30 UTC"):]
    sec = sec[sec.index("## off: performable set"):sec.index("## all3: performable set")]
    want = {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (\w+) \| \d \| ([\d.]+) \+-", sec, re.M)}
    for stem, a in G_ARMS.items():
        got = round(float(np.mean(g["per"][stem])), 1)
        if a in want and abs(got - want[a]) > 0.051:
            raise SystemExit(f"release_numbers: general {a} {got} != measure file {want[a]}")
    t = (M / "R4_ZEROSHOT_JAW_20261203.md").read_text()
    names = {"Ten": "ours kitchen-targeted 10", "Thirty": "ours kitchen-targeted 30", "Hundred": "ours kitchen-targeted 100",
             "ThreeHundred": "ours kitchen-targeted 300", "Thousand": "ours kitchen-targeted 1,000",
             "ThreeThousand": "ours kitchen-targeted 3,000", "TenThousand": "ours kitchen-targeted 10,000",
             "ArtKitchen": "Articraft, kitchen categories, 300", "ArtAll": "Articraft, all categories, 300",
             "PnKitchen": "PartNet, kitchen categories, 300", "PnAll": "PartNet, all categories, 300",
             "Generic": "ours generic (untargeted), 300"}
    for stem, nm in names.items():
        m = re.search(r"^\| " + re.escape(nm) + r" \| \d \| ([\d.]+) \+-", t, re.M)
        got = round(float(np.mean(k["per"][stem])), 1)
        if m and abs(got - float(m.group(1))) > 0.051:
            raise SystemExit(f"release_numbers: kitchen {nm} {got} != measure file {m.group(1)}")


def kitchen_md() -> str:
    """Markdown of the kitchen test on both performable sets (for docs/simready/next/measure/ARXIV_KTEST_VALID_20261203.md)."""
    a, b = kitchen(valid_only=False), kitchen(valid_only=True)
    out = [f"| training assets | all {len(a['S'])} performable (incl. self-opening) | valid {len(b['S'])} performable "
           f"({len({_fix(x[0]) for x in b['S']})} fixtures; paper) |", "|---|---|---|"]
    for stem in K_ARMS:
        if stem in b["per"]:
            out.append(f"| {stem} | {np.mean(a['per'][stem]):.1f} | {np.mean(b['per'][stem]):.1f} "
                       f"({' / '.join(f'{x:.1f}' for x in b['per'][stem])}) |")
        else:
            out.append(f"| {stem} | missing | missing |")
    out += ["", "| difference | all performable | valid performable (paper) |", "|---|---|---|"]
    for stem, (x, y) in K_DIFFS.items():
        if x in b["T"] and y in b["T"]:
            ea, la, ha = diff(a, x, y)
            eb, lb, hb = diff(b, x, y)
            out.append(f"| {x} minus {y} | {ea:+.1f} [{la:+.1f}, {ha:+.1f}] | {eb:+.1f} [{lb:+.1f}, {hb:+.1f}] |")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    if "--kitchen-md" in sys.argv:
        print(kitchen_md())
        raise SystemExit
    out = []
    tabs = emit(lambda n, v, s: out.append(f"{n} = {v}"))
    if os.environ.get("RCV_CHECK"):
        check(tabs)
    print("\n".join(out))
