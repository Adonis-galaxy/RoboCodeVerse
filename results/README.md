# results/

`policy_rolls/` holds every per-task evaluation record that `robocodeverse/paper/release_numbers.py` reads: one jsonl
row per (test object, joint) and checkpoint, written by `jaw.py roll`.

| field | meaning |
|---|---|
| `pkg` | `kitchen_test/<RoboCasa fixture>/adjacent` or `general_test/<PartNet-Mobility object>/adjacent` |
| `joint` | the joint to open |
| `ok` | the joint opened at least 50 % of its stroke |
| `frac` | opened fraction of the stroke |
| `grasps`, `why`, `held_by`, `held_target`, `note` | executor diagnostics |

File names: `<arm>_s<seed>`; `kscale_wide/test_kitchen_mix_<N>{rs}_w4_s<k>.jsonl` is the kitchen test of the policy
trained on N kitchen-pool assets; `p2generic/test_target<N>_s<k>_v2.jsonl` (+ `p2generic_laptopfix/..._off.jsonl`, the
corrected laptop tasks) is the general test of the policy trained on N general-pool assets; `oracle` rows define the
oracle-performable task sets; `main3/test_tasks_valid.jsonl` lists the kitchen tasks after removing self-opening joints.
`*.npz.txt` files list the assets that yield training data (their count is reported in the paper).

`release_numbers.py --kitchen-md` prints the kitchen table on both task sets.  `RCV_CHECK=1` additionally asserts
equality with two internal measure tables, which are not shipped.
