# robocodeverse/: from descriptions to policy numbers

| paper | script | notes |
|---|---|---|
| Sec. 4.1 descriptions (product-type names only) | `generation/make_prompts.py`, `generation/make_prompts_big.py`, `generation/categories/*.json` | the batteries actually used are in `prompts/` |
| Sec. 3.1-3.3 generation loop | `harness/` (`codeverse3d.sim`), driven by `generation/generate_pool.sh` | one run per description |
| Sec. 3.4 evaluator v6, verified rate | `evaluator/evaluate_pool.sh` (`eval/bench/sim_audit.py`, `eval/bench/op_spec.py`, `evaluator/rounds_v6.py`, `evaluator/analysis_v6.py`) | `eval_v6_exact.patch` for bit-exact verdicts |
| Sec. 3.5 policy data | `policy/prepare_data.sh` (`grasp_labels.py`, `asset_front_vis.py`, `free_open.py`, `asset_preopen.py`, `jaw.py data`, `pose_labels.py`) | CPU |
| Sec. 3.5 policy training and executor | `policy/train_eval.sh` (`jaw.py train`, `jaw.py roll`) | one GPU per checkpoint |
| LEAP hand and other end-effectors | `policy/ee_matrix.py`, `policy/dexhand.py` | needs MuJoCo Menagerie's LEAP hand (`RCV_LEAP_XML`) |
| held-out tests | `testsets/robocasa_prep.py`, `testsets/policy_sets.py`, `testsets/partnet_general_prep.py` | needs RoboCasa and PartNet-Mobility; see below |
| Fig. 3 / Tab. S-curve, library comparison, pooled numbers | `paper/release_numbers.py` over `../results/policy_rolls/` | reproduces the paper's macros from the released records |

## Which code produced the released assets

Every run records the harness commit in `telemetry/settings.json` (`harness_git_sha`, also in the asset manifest).

| assets | harness | planner | coder |
|---|---|---|---|
| kitchen pool (`kitchen`, `kitchen_g4`, `kitchen_big_b{1,2,3}_{37,38,g4}`) | f47753ff; part of b3 on e74f2441 (a headless-Chrome fix); "-dirty" = the 2-line `sim/checks.py` change later committed as 4592983c | gemini-3.7-flash | 3.7 Flash, 3.8 Flash, Gemini 4 Argon by sha1(id) mod 4 |
| general pool (`generic_target_g4_*`) | fd11ca22; "-dirty" = a local key-pool change and an off-by-default feedback flag; runs on a second server recorded no sha | gemini-3.8-flash | Gemini 4 Argon; b4e/b4g Hydrogen, b4f/b4h Carbon |
| evaluator v6 (all verdicts) | c20f6843 = this tree + `evaluator/eval_v6_exact.patch` | | op spec: gemini-4-argon |

`harness/` here is fd11ca22, which contains every commit the generation runs used.

## Not yet self-contained

* `testsets/`: written against our local copies of RoboCasa and PartNet-Mobility (paths now come from `RCV_DATA` /
  `RCV_WORK`); they also read exclusion lists (training objects removed from the general test) that are not shipped.
  The task ids, joints and per-task results of both tests are in `results/policy_rolls/`.
* The vision-language-action experiment (RoboCasa fixture conversion, MimicGen demonstrations, pi0.5 LoRA via openpi):
  not in this release yet.
* The controlled 1,000-description campaign, the simulator-off and feedback ablations, defect injection, the Isaac Sim
  replay and the real-robot test: their drivers are research scripts tied to our servers and are not in this release.
* Numbers outside `paper/release_numbers.py` (Table 1, ablations, cost, VLA) are not recomputed from released files.
