# RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation

**Project page:** https://adonis-galaxy.github.io/RoboCodeVerse/ &nbsp; **Paper:** [arXiv:2612.10470](https://arxiv.org/abs/2612.10470) &nbsp;
**Assets:** [Hugging Face](https://huggingface.co/datasets/RoboCodeVerse/RoboCodeVerse-assets) &nbsp; **Policy checkpoints:** [Hugging Face](https://huggingface.co/RoboCodeVerse/RoboCodeVerse-policy)

Ziyao Zeng<sup>1,\*,†</sup>, Xinlei Yu<sup>2,\*</sup>, Yipeng Gao<sup>2,\*</sup>, Zeqing Wang<sup>2</sup>, Xiatao Sun<sup>1</sup>,
Hao Wang<sup>3</sup>, Shenyuan Gao<sup>4</sup>, Ziyu Guo<sup>3</sup>, Yuan Tian<sup>5</sup>, Zihan Wang<sup>6</sup>,
Fengyu Yang<sup>1</sup>, Renrui Zhang<sup>7</sup>, Yunhao Ge<sup>2</sup>, Heather Culbertson<sup>2,‡</sup>, Daniel Rakita<sup>1,‡</sup>

<sup>1</sup>Yale University &nbsp; <sup>2</sup>University of Southern California &nbsp; <sup>3</sup>Google DeepMind &nbsp; <sup>4</sup>NVIDIA &nbsp;
<sup>5</sup>Meta Reality Labs &nbsp; <sup>6</sup>2077AI &nbsp; <sup>7</sup>Independent Researcher

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Project lead &nbsp; <sup>‡</sup>Equal advising

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/yale_white.png"><img src="docs/assets/logos/yale_color.png" height="24" alt="Yale University"></picture>
  &nbsp;&nbsp;&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/usc_white.png"><img src="docs/assets/logos/usc_color.png" height="24" alt="University of Southern California"></picture>
  &nbsp;&nbsp;&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/gdm_white.png"><img src="docs/assets/logos/gdm_color.png" height="30" alt="Google DeepMind"></picture>
  &nbsp;&nbsp;&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/nvidia_white.png"><img src="docs/assets/logos/nvidia_color.png" height="24" alt="NVIDIA"></picture>
  &nbsp;&nbsp;&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/meta_white.png"><img src="docs/assets/logos/meta_color.png" height="24" alt="Meta Reality Labs"></picture>
  &nbsp;&nbsp;&nbsp;
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/a2077_white.png"><img src="docs/assets/logos/a2077_color.png" height="24" alt="2077AI"></picture>
</p>

<p align="center">
  <img src="media/teaser.jpg" width="100%" alt="RoboCodeVerse: (a) generated assets manipulated in simulation, (b) simulator feedback turns a blocked oven door into a verified asset, (c) policy success grows with more generated assets">
</p>

## News

- **2026-12-08**: The paper is on [arXiv](https://arxiv.org/abs/2612.10470).
- **2026-12-07**: Code, the 19,849 generated assets and the policy checkpoints are released.

## Demo

<p align="center">
  <img src="media/demo_preview.gif" width="100%" alt="Key demos: a coding model writes a microwave as code from one sentence; simulator feedback turns a blocked oven door into a verified asset; policies trained on generated assets open objects they have never seen; zero-shot on a real robot">
</p>

The full demo video, more videos and an interactive viewer of the assets are on the
[project page](https://adonis-galaxy.github.io/RoboCodeVerse/).

## Pipeline

<p align="center">
  <img src="media/pipeline.jpg" width="100%" alt="RoboCodeVerse pipeline">
</p>

A planner LLM turns a short product description into a typed plan, a coding LLM writes a Python program that builds an
articulated asset (Blender geometry + URDF kinematics + declared physics), MuJoCo executes it after every revision and
returns structured, quantitative failure reports, and the loop repeats. An independent evaluator then decides which
delivered assets are *verified*. A point-cloud policy trained on the generated assets is evaluated on held-out
RoboCasa and PartNet-Mobility objects, and MimicGen adapts RoboCasa's human demonstrations to the generated assets to
fine-tune the vision-language-action model π<sub>0.5</sub>.

## Results

<p align="center">
  <img src="media/scaling.png" width="85%" alt="Policy success versus the number of generated training assets">
</p>

Success of the policy trained only on generated assets versus their number (log x-axis), on 279 held-out RoboCasa
kitchen tasks (a) and 120 held-out PartNet-Mobility tasks (b); the line connects policies trained for the same 156,300
steps at every size. Articraft and PartNet-Mobility: 300 assets each (in (b) also all usable Articraft records); dotted
line in (a): trained on RoboCasa's own fixtures outside the test. 10k\*: the same 10,000 assets trained for four times
as many steps (one seed). Large markers: mean over seeds; small: each seed.

<p align="center">
  <img src="media/vla.png" width="60%" alt="pi0.5 success versus the number of generated training assets">
</p>

π<sub>0.5</sub> fine-tuned on demonstrations on generated assets: success on 56 held-out RoboCasa fixtures, averaged over
8 tasks, versus the number of training assets.

## Repository layout

The project page source is in [`docs/`](docs/).

| folder | what |
|---|---|
| `harness/` | the generation harness (python package `codeverse3d`, CLI `3dcode`), built on [3DCodeVerse](README_3DCodeVerse.md); our additions are the simulator-in-the-loop parts (`codeverse3d/sim/`, the sim gates, physics declaration, structure guard) |
| `eval/bench/` | the battery runner that generates a pool (`compare_backends.py`), the asset exporter/auditor (`sim_audit.py`), the operation-spec writer of the evaluator (`op_spec.py`) |
| `robocodeverse/generation/` | description writer (product-type names only) and the pool driver |
| `robocodeverse/prompts/` | the exact description batteries of the kitchen pool and the general pool |
| `robocodeverse/evaluator/` | evaluator v6 (operable + structurally plausible = verified) and its driver |
| `robocodeverse/policy/` | the flow / grasp point-cloud policy (FlowBot3D-style DGCNN), its simulator labels, training and the scripted executor |
| `robocodeverse/testsets/` | how the held-out RoboCasa and PartNet-Mobility test packages were built (needs the third-party assets) |
| `robocodeverse/paper/` | `release_numbers.py`: recomputes the scaling-curve and library-comparison numbers from `results/` |
| `results/policy_rolls/` | every per-task policy evaluation record behind those numbers |

Assets (programs, plans, MJCF/URDF, meshes, evaluation records, verified flag) are released separately on the
Hugging Face Hub: [`RoboCodeVerse/RoboCodeVerse-assets`](https://huggingface.co/datasets/RoboCodeVerse/RoboCodeVerse-assets) (kitchen pool 10,000 assets, general pool 9,849).
The point-cloud policy checkpoints of the 10,000-asset point (one per pool, the best of three seeds; the paper reports
the seed mean) are at [`RoboCodeVerse/RoboCodeVerse-policy`](https://huggingface.co/RoboCodeVerse/RoboCodeVerse-policy); its model card shows how to roll them with
`robocodeverse/policy/jaw.py roll`.

## Install

Linux x86_64, Python 3.13, Node 20.6+, Blender 4.2+ (headless).

```bash
git clone https://github.com/Adonis-galaxy/RoboCodeVerse && cd RoboCodeVerse
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e "harness[urdf,mesh,mcp,sim]"
(cd harness/runtime_js && npm ci)                  # headless renderer for the judge
npm install -g @google/gemini-cli@0.57.0          # the coding agent; see robocodeverse/generation/patch_gemini_cli.sh
pip install torch scipy rtree embreex pyyaml      # policy (pick the torch build that matches your CUDA driver, or CPU)
export GEMINI_API_KEYS="key1,key2"                # or GEMINI_API_KEY; keys are only ever read from the environment
3dcode doctor
```

gemini-cli 0.57.0 waits at most 60 s for response headers, and Gemini 4 / 3.8 Flash often think longer on coding
requests.  All runs of the paper used a copy with a 10-minute timeout:

```bash
mkdir -p work && bash robocodeverse/generation/patch_gemini_cli.sh "$(npm root -g)/@google/gemini-cli" work/gemini-cli
export C3D_BINARIES__GEMINI_CLI=$PWD/work/gemini-cli/bundle/gemini.js    # generate_pool.sh also reads RCV_GEMINI_CLI
```

## One asset, end to end

```bash
export C3D_RENDER_GPU=off C3D_SIM_GATE=1 C3D_SIM_GRIPPER=1 C3D_SIM_PICK_MARGIN=0.1 C3D_SIM_UNTIL_PASS=1 \
       C3D_SIM_PHYSICS=1 C3D_SIM_REALISM=1 C3D_SIM_COVERAGE=1
3dcode make "A mini cylindrical air fryer with a front timer dial and a pullout crisper drawer." \
  --track articulated_object --language urdf_blender \
  --generator gemini-cli:gemini-4-argon --rounds 6 --max-minutes 180
```

The run directory holds the program of every round (a git commit per round), `plan.json`, `physics.json`,
`record.json` with the simulator reports and judge scores, and the delivered asset in `deliverable/`.

Models: without `--planner` / `--judge` the harness defaults apply (planner `gemini:gemini-3.7-flash`, judge
`gemini:gemini-3.1-pro-preview`), and the in-loop structure guard (`C3D_SIM_REALISM`) always uses the settings default
`C3D_DEFAULT_JUDGE`, not `--judge`.  To put every call on one model, e.g. for a cheap first run:

```bash
export C3D_DEFAULT_PLANNER=gemini:gemini-3.8-flash C3D_DEFAULT_JUDGE=gemini:gemini-3.8-flash \
       C3D_DEFAULT_CAPTIONER=gemini:gemini-3.8-flash
3dcode make "A mini cylindrical air fryer with a front timer dial and a pullout crisper drawer." \
  --track articulated_object --language urdf_blender \
  --generator gemini-cli:gemini-3.8-flash --rounds 2 --max-minutes 30
```

## A pool, the evaluator, the policy

```bash
bash robocodeverse/generation/generate_pool.sh robocodeverse/prompts/kitchen/simready_kitchen_big_b1_g4.yaml \
     harness:gemini-cli:gemini-4-argon work/gen/kitchen_big_b1_g4
bash robocodeverse/evaluator/evaluate_pool.sh work/gen/kitchen_big_b1_g4 harness:gemini-cli:gemini-4-argon
bash robocodeverse/policy/prepare_data.sh  work/gen/kitchen_big_b1_g4/eval/pkgs.txt work/policy
bash robocodeverse/policy/train_eval.sh    work/policy 0 <test_tasks.jsonl>      # seed 0; 156,300 steps
```

Overrides (environment; unset = the paper's settings): `generate_pool.sh` reads `RCV_JUDGE` (in-loop and final judge),
`RCV_ROUNDS`, `RCV_MAX_MINUTES` and takes the planner as its fifth argument; `evaluate_pool.sh` reads
`RCV_OP_SPEC_MODEL`, `RCV_OP_SPEC_FALLBACK` and `RCV_STRUCTURE_JUDGES`.  `generate_pool.sh` also follows the
`C3D_DEFAULT_*` role defaults above.  `train_eval.sh <work dir> <seed> - [steps]` trains without a test set (the held-out test packages
are built by `robocodeverse/testsets/` from the RoboCasa and PartNet-Mobility downloads).

Each script states its inputs, outputs and the exact settings of the paper at its top. See
`robocodeverse/README.md` for the full map from paper sections to scripts, and what is not yet self-contained.

## Paper numbers from the released records

```bash
python robocodeverse/paper/release_numbers.py     # prints the macros of the scaling curve and library comparison
```

## License and attribution

Code: Apache-2.0 (`LICENSE`). `harness/` and `eval/bench/` are derived from 3DCodeVerse (Apache-2.0); see `NOTICE`.
Assets on Hugging Face: CC-BY-4.0. Policy checkpoints: Apache-2.0.
Held-out test objects come from RoboCasa and PartNet-Mobility and are not redistributed; `robocodeverse/testsets/`
rebuilds them from the original downloads.

## Citation

```bibtex
@article{robocodeverse2026,
  title  = {RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation},
  author = {Zeng, Ziyao and Yu, Xinlei and Gao, Yipeng and Wang, Zeqing and Sun, Xiatao and Wang, Hao and Gao, Shenyuan and
            Guo, Ziyu and Tian, Yuan and Wang, Zihan and Yang, Fengyu and Zhang, Renrui and Ge, Yunhao and Culbertson, Heather and
            Rakita, Daniel},
  journal= {arXiv preprint arXiv:2612.10470},
  year   = {2026}
}
```
