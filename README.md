# Noob Master: Imitation-Augmented Reinforcement Learning for Cooperative Multi-Agent Robo-Soccer

**EEEE-547/647 — AI Explorations, Rochester Institute of Technology**  
Project student: Diganta Das

## Overview

`noob_master` is a two-robot Tier 1 (`Discrete(9)`) team for the course's `grid2v2` Robo-Soccer arena. It uses observation-derived physics features, a shared neural actor, behavior cloning with dataset aggregation, proximal policy optimization (PPO), and a final league continuation stage. The deployed team uses saved NumPy weights and does not require retraining or a GPU to play.

The primary report results use the evaluations rerun on Windows on December 9, 2026: **120 wins in 120 baseline matches** for the final controller, 1,605 goals for, 35 against, and no recorded strikes or forfeits. The final controller earned 89/100 points in the internal round robin. These are results against familiar training opponents, not evidence of generalization to unseen teams.

## Repository structure

```text
README.md
.gitignore
teams/
  noob_master/                 # Final deployable team: agent, features, saved weights
training/
  common.py                    # Arena and repository paths
  envs.py                      # Vector environment, reward and opponent sampling
  bc.py                        # Imitation initialization
  train_ppo.py                 # PPO and league training
  export.py                    # Export SB3 models to NumPy teams
  evaluate.py                  # Baseline evaluation
  round_robin.py               # Internal policy comparisons
  behaviour.py                 # Replay-based behavioral statistics
  eval_checkpoints.py          # Evaluation of saved training checkpoints
  plots.py                     # Learning curves and underlying CSV files
  tables.py                    # Main result tables
  summarize.py                 # Training summary utilities
  final_eval.sh                # Original, larger evaluation protocol (not the report protocol)
  pool/                        # Exported BC, PPO and league policies
models/                        # BC state, final PPO models and intermediate checkpoints
data/
  eval/                        # Baseline series, round robin, behavior and summary tables
  figures/                     # Learning curves and their underlying CSV files
  ppo_full_bc_s0/              # Config, training logs and checkpoint evaluations
  ppo_full_bc_s1/
  ppo_full_bc_s2/
  ppo_full_scratch_s0/
  ppo_league_s0/
supplementary/                 # Match videos, replay JSON and goal highlights
```

The official course arena is an external dependency, not part of this repository. Obtain `project_student.zip` from the course site or the instructor. Do not commit the official arena or include it in the submission ZIP. The repository's `.gitignore` excludes `arena/`.

## 1. Environment setup

### Windows (Anaconda Prompt)

The following commands use Windows CMD syntax, as used for the local evaluation. Run them from the repository root (the directory containing `training/`, `teams/`, and `README.md`). If the environment already exists, skip its creation.

```cmd
conda create -n robosoccer python=3.13 -y
conda activate robosoccer
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy gymnasium pettingzoo stable-baselines3 supersuit matplotlib scipy pandas pillow "imageio[ffmpeg]"
```

The original training checkpoints record Python 3.13.18, PyTorch 2.15.0, Stable-Baselines3 2.9.2, NumPy 2.5.3 and Gymnasium 1.4.0. The original training environment reports PettingZoo 1.27.0. The Windows installation transcript for the later evaluation records NumPy 2.5.5, Gymnasium 1.4.0, PettingZoo 1.28.0, Stable-Baselines3 2.9.2, SuperSuit 3.11.0 and imageio 2.38.2. The full Windows environment was not captured in the supplied results archive; the installation above is not an exact lockfile. If available, use the dependency versions in `requirements.txt` generated from the working environment. Checkpoint loading and fresh training are not guaranteed across arbitrary library versions.

### Install the official arena

Extract the official `project_student.zip` and copy its complete `arena/` folder to the repository root. For a clean checkout with the course ZIP in that directory, the following commands locate and copy the arena (run once):

```cmd
powershell -NoProfile -Command "Expand-Archive -LiteralPath 'project_student.zip' -DestinationPath '..\robosoccer_course_files' -Force"
powershell -NoProfile -Command "$a = Get-ChildItem '..\robosoccer_course_files' -Directory -Recurse -Filter 'grid2v2' | Select-Object -First 1; if (!$a) {throw 'Arena not found'}; if (Test-Path 'arena') {throw 'arena already exists; verify its contents instead'}; Copy-Item $a.Parent.FullName -Destination 'arena' -Recurse"
```

If using the larger `ai_project.zip` course website archive instead, extract it first and locate the nested `Project/project_student.zip` (also distributed under `docs/downloads/`). It is that inner archive, not the website itself, which contains the complete arena. Do not use the HW4 environment in place of the final-project arena.

Expected layout:

```text
repository-root/
  arena/
    grid2v2/
    baselines/
    tools/
    teams/
  teams/noob_master/
  training/
  models/
  data/
  supplementary/
  README.md
```

Configure paths and numerical library threads in the same terminal:

```cmd
set "ARENA=%CD%\arena"
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
python -c "import numpy, torch, gymnasium, pettingzoo, stable_baselines3; print('Dependencies imported successfully')"
dir arena
```

On Linux/macOS, install the same Python dependencies in an environment, then run `export ARENA="$PWD/arena" PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` from the repository root. The Python scripts below are the same on all platforms; replace CMD `for %s ...` loops with shell loops or individual commands.

## 2. Quick start: play the saved team

No training is required. From the repository root:

```cmd
python -u training/evaluate.py teams.noob_master --games 2 --series 1 --procs 2
```

This is the same eight-match smoke test used in the Windows verification. The recorded output was:

```text
teams.noob_master vs baselines.random: W2 D0 L0 (35-0)
teams.noob_master vs baselines.scripted: W2 D0 L0 (20-2)
teams.noob_master vs baselines.scripted_box: W2 D0 L0 (23-2)
teams.noob_master vs baselines.learned: W2 D0 L0 (31-0)
```

For the official standalone match-runner test, copy the final team into the local arena's team folder, then run the instructor's three-game check:

```cmd
xcopy teams\noob_master arena\teams\noob_master\ /E /I /Y
cd arena
python -m grid2v2.match --red teams.noob_master --blue baselines.scripted --games 3
cd ..
```

The copied team under `arena/teams/` is only a local convenience. If retraining or exporting new weights, refresh that copy or remove it before evaluating so it does not shadow the root team folder. The instructor can instead use the final `teams/noob_master/` folder directly with a fresh reference arena. Match execution uses NumPy and the arena's own dependencies; the neural policy is not trained during a match.

## 3. Reproduce the report's verified evaluation

Use a fresh checkout or back up `data/` before rerunning: these commands overwrite the corresponding result files. Use the saved models and exported policies shipped in the repository. Do not run the optional retraining section first if the goal is to verify the exact submitted checkpoints.

Run the following block directly in **Anaconda Prompt** from the repository root. This is the reduced evaluation protocol executed on Windows, not the older 400-match final-team protocol in `training/final_eval.sh`.

```cmd
set "ARENA=%CD%\arena"
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1

python -u training/evaluate.py teams.noob_master --games 10 --series 3 --seed 1000 --procs 4 --out data/eval/noob_master.json
for %s in (0 1 2) do python -u training/evaluate.py pool.ppo_full_bc_s%s_final --games 10 --series 3 --seed 1000 --procs 4 --out data/eval/ppo_full_bc_s%s.json
python -u training/evaluate.py pool.bc_full --games 10 --series 3 --seed 1000 --procs 4 --out data/eval/bc_only.json
python -u training/evaluate.py pool.ppo_full_scratch_s0_final --games 10 --series 3 --seed 1000 --procs 4 --out data/eval/ppo_full_scratch_s0.json
python -u training/round_robin.py
python -u training/behaviour.py teams.noob_master
python -u training/behaviour.py pool.bc_full
python training/plots.py --runs ppo_full_bc_s0,ppo_full_bc_s1,ppo_full_bc_s2 --scratch ppo_full_scratch_s0
python training/tables.py
```

Run each command successfully before proceeding. CMD continues after a failed command; do not mistake a regenerated summary of old data for a successful new evaluation. In a `.bat` file use `%%s` rather than `%s`. On Linux/macOS use `for s in 0 1 2; do python -u training/evaluate.py pool.ppo_full_bc_s${s}_final --games 10 --series 3 --seed 1000 --procs 4 --out data/eval/ppo_full_bc_s${s}.json; done` for the three-seed loop.

| Evaluation | Matches | Protocol |
|---|---:|---|
| Final team vs four baselines | 120 | 3 series × 10 games × 4 opponents |
| Three BC + PPO seeds vs baselines | 360 | Same protocol per trained policy |
| BC only vs baselines | 120 | Same protocol |
| Scratch PPO vs baselines | 120 | Same protocol |
| Six-policy internal round robin | 300 | 15 pairings × 20 games, seed 4242 |
| Behavioral analysis | 60 | Two policies × three opponents × ten games, seeds 900–909, measured team red |
| **Total** | **1,080** | Excludes smoke test, archived checkpoint evaluations and other diagnostics |

For baseline evaluation, series seeds are 1000, 2000 and 3000 and sides alternate within each series. The round robin uses two worker processes internally. The baseline evaluation uses four workers as above; reduce `--procs` if resources are limited. Timing and scores may vary across hosts, software versions and arena versions. Evaluation runtime depends on the machine.

### View the results

```cmd
type data\eval\summary.md
explorer data\figures
explorer data\eval
```

## 4. Results and evidence

The following table summarizes the verified baseline evaluation, with four opponents and 30 matches per opponent for each policy. Goal difference is the mean number of goals for minus goals against per game. SD is the **population standard deviation across the three series means** (`np.std`, `ddof=0`), not variation across independently trained models.

| Policy | Random | Scripted | Scripted Box | Learned | Total W–D–L |
|---|---:|---:|---:|---:|---:|
| BC only | 15.40 ± 0.93 | 0.00 ± 0.51 | −1.87 ± 0.94 | −0.47 ± 0.21 | 52–22–46 |
| PPO from scratch | 0.00 ± 0.00 | −3.80 ± 0.49 | −10.20 ± 0.22 | −0.13 ± 0.09 | 0–57–63 |
| BC + PPO, seed 0 | 19.03 ± 0.54 | 8.13 ± 0.69 | 6.70 ± 0.78 | 18.17 ± 0.38 | 119–1–0 |
| BC + PPO, seed 1 | 19.03 ± 0.26 | 7.90 ± 0.51 | 7.57 ± 0.92 | 18.07 ± 0.56 | 120–0–0 |
| BC + PPO, seed 2 | 18.40 ± 0.65 | 7.83 ± 0.41 | 6.07 ± 0.56 | 18.00 ± 0.62 | 120–0–0 |
| **Final league PPO** | **17.17 ± 1.65** | **8.80 ± 0.16** | **8.30 ± 0.22** | **18.07 ± 0.42** | **120–0–0** |

Internal round-robin points (one per win, half per draw, 100 available per policy): league 89, BC + PPO seed 0: 67, seed 1: 63.5, seed 2: 60, BC only: 20, scratch PPO: 0.5.

### Output files

| File | Evidence |
|---|---|
| `data/eval/summary.md` | Baseline series statistics, W–D–L and round-robin tables |
| `data/eval/noob_master.json` | Final-team evaluation |
| `data/eval/ppo_full_bc_s{0,1,2}.json` | Three BC-initialized PPO policy evaluations |
| `data/eval/bc_only.json` | Imitation-only control |
| `data/eval/ppo_full_scratch_s0.json` | Scratch control |
| `data/eval/round_robin.json` | Fifteen head-to-head pairings |
| `data/eval/behaviour_noob_master.json` | Final team behavior |
| `data/eval/behaviour_bc_full.json` | BC-only behavior |
| `data/figures/training_curves.png` and `.csv` | Sampled training episodes and three-seed min–max bands |
| `data/figures/checkpoint_eval.png` and `.csv` | Greedy checkpoint evaluation and underlying values |
| `data/<run>/config.json`, `episodes.csv`, `progress.csv`, `log.txt` | Exact run arguments and original training records |
| `models/bc/bc_log.json` | BC collection, accuracy and timing |
| `supplementary/match_vs_learned.mp4`, `match_vs_scripted_box.mp4`, `goals_vs_scripted.gif` | Archived example matches and goal highlights |
| `supplementary/match_vs_*.json` | Archived match replays |

Behavioral `to_mate` counts include subsequent same-team recoveries and do not distinguish self-recoveries from teammate receptions. Do not interpret them as confirmed intentional passes.

### Regenerate the learning curves from checkpoints (optional)

The Windows verification reused the original training and checkpoint records. It regenerated the figures, but did not retrain or rerun the checkpoint evaluation. To reproduce the underlying checkpoint measurements:

```cmd
for %s in (ppo_full_bc_s0 ppo_full_bc_s1 ppo_full_bc_s2 ppo_full_scratch_s0 ppo_league_s0) do python -u training/eval_checkpoints.py %s --games 10 --procs 4
python training/plots.py --runs ppo_full_bc_s0,ppo_full_bc_s1,ppo_full_bc_s2 --scratch ppo_full_scratch_s0
```

Each checkpoint is evaluated against all four baselines. This adds roughly 2,000 matches. The standard plot script plots stage-2 BC+PPO runs and scratch training data; the checkpoint panel summarizes the specified BC+PPO runs. It also includes a self-play training series when available. A report-specific version excluding self-play or changing the layout requires its own plotting code; the standard command need not reproduce the exact appearance of the typeset paper figure.

### Additional report diagnostics

The revised report describes a separate 6,000-call deployment profile and controlled-shot diagnostic (300 trials per condition). The scripts and raw trial/profile results for those two diagnostics were not present in the original repository ZIP or the verified-results ZIP reviewed for this README. They are separate from the 1,080-match protocol above. The supplied commands reproduce the baseline, round-robin, behavior and learning-curve experiments, not those two additional diagnostics. Include their original scripts, invocation commands, configurations, and raw outputs if retaining those measurements in the final report; otherwise qualify or omit the unsupported numbers. The archived replays are included.

## 5. Model and training configuration

Each robot receives an 81-dimensional input: 25 flattened observation and identity features, 28 kick-preview features, eight relative-position features, ten ball-flight features, and ten possession and zone features. The shared actor has two 128-unit tanh layers and nine output logits (28,169 trainable parameters). A separate scalar critic is used in PPO. At deployment, the actor selects the largest valid logit and suppresses kicks when the robot does not possess the ball.

| Stage | Settings |
|---|---|
| Behavior cloning | Seed 0, three rounds × 40,000 game steps, 240,000 labels, Adam 0.001, 12 epochs per round, batch 512, label smoothing 0.05 |
| Stage-2 PPO | Seeds 0, 1, 2; 5M requested agent steps each; shared cloned initialization; critic warm-up threshold 100k |
| Scratch PPO | Seed 0, same nominal PPO budget, no imitation or actor freezing |
| League continuation | Seed 10, initialized from stage-2 seed 0, 5M more agent steps, LR 0.0001 |
| PPO settings | 16 parallel games / 32 robot slots, rollout 512, batch 2048, four epochs, gamma 0.995, GAE lambda 0.95, clip 0.2, entropy 0.01, value coefficient 0.5, max gradient norm 0.5 |
| Reward | +1 per goal, −1 per concession, plus potential-based shaping scaled by 0.25 |
| Self-play | Snapshots approximately every 500k agent steps; latest three, 20% stage 2 and 25% league once available |

Stage-2 base opponent probabilities are 10% random, 35% scripted, 25% scripted_box, and 30% learned, rescaled when historical snapshots are used. The league base pool gives 20% to each stage-2 final and 4%, 14%, 14%, 8% to the four baselines; this pool is rescaled to 75% once league snapshots are available. The 600-step match limit is treated as a truncation for value bootstrapping during training.

Exact arguments are in `data/<run>/config.json`; see the implementation for the complete formulation. Full rollouts produce 5,013,504 agent transitions per RL run. Original logs report approximately 12–14 minutes per PPO run on CPU, with concurrent runs on two CPU cores. These timings are from the original training environment, not measurements of training on the Windows evaluation machine.

## 6. Optional: reproduce training from scratch

Use a separate fresh working copy. The following commands overwrite checkpoints, exported policies and training logs; the original saved-model verification in Section 3 does not require this step. The implementation uses CPU training; switching to GPU is not necessary.

```cmd
python -u training/bc.py --rounds 3 --steps 40000 --seed 0
python -u training/train_ppo.py --run ppo_full_scratch_s0 --seed 0 --steps 5000000 --selfplay 0.2
for %s in (0 1 2) do python -u training/train_ppo.py --run ppo_full_bc_s%s --seed %s --steps 5000000 --bc models/bc/bc_policy.pt --critic-warmup 100000 --selfplay 0.2
python -u training/train_ppo.py --run ppo_league_s0 --seed 10 --steps 5000000 --init models/ppo_full_bc_s0/model.zip --lr 1e-4 --selfplay 0.25 --pool "baselines.random:0.04,baselines.scripted:0.14,baselines.scripted_box:0.14,baselines.learned:0.08,pool.ppo_full_bc_s0_final:0.2,pool.ppo_full_bc_s1_final:0.2,pool.ppo_full_bc_s2_final:0.2"
python -u training/export.py models/ppo_league_s0/model.zip teams/noob_master
```

For Bash, replace the PPO loop with:

```bash
for s in 0 1 2; do
  python -u training/train_ppo.py --run ppo_full_bc_s${s} --seed "$s" --steps 5000000 --bc models/bc/bc_policy.pt --critic-warmup 100000 --selfplay 0.2
done
```

The original checkpoints came from AI-assisted cloud execution. Local Windows verification evaluated those saved policies and regenerated figures/tables, rather than independently reproducing their training. Retraining is seeded but is not guaranteed to produce identical weights or scores across machines. After retraining, repeat Section 3 and the optional checkpoint evaluation, using fresh logs; do not mix original and new model results.

## 7. Limitations

- All four baseline opponents appeared during training. The stage-2 finals were also part of the league pool.
- The three BC+PPO seeds share a single cloned initialization. BC, scratch PPO and league each have one recorded training run.
- The scratch comparison includes both imitation initialization and critic warm-up; it does not isolate their respective effects.
- League continuation adds training steps and uses a different learning rate and opponent mixture. Its advantage cannot be attributed exclusively to league training.
- No hyperparameter search or isolated feature/shaping ablation was performed. Series-level variability and training-seed variability are distinct. No formal significance test is reported.
- Training uses sampled unmasked actions and time-limit bootstrapping; deployment uses masked greedy actions in finite matches.

## 8. AUTHORSHIP

**Student and project submission:** Diganta Das. This is an individual project submission. The student performed the Windows environment setup, installed the official course arena, ran the smoke test and the saved-policy evaluation commands, reproduced baseline and internal comparisons and behavioral results, and regenerated the figures and tables on December 9, 2026. These evaluation activities are distinct from original implementation and training. Individual submission is subject to the instructor's approval under the project brief.

**Original AI-assisted implementation and training:** As disclosed in the original repository README, the code in `teams/noob_master/` and `training/`, the initial README, and the original cloud training and evaluation runs were produced by Claude (Anthropic; identified in the original disclosure as Claude Fable 5.2) in a session on November 15, 2026. The tool selected the original feature representation, reward shaping, hyperparameters, opponent pools, cloning warm start and league continuation approach. The student's role should not be confused with independently writing all of that implementation or independently conducting the initial training runs.

Original Claude prompts, retained from the source README:

1. Provided the course files (`ai_project.zip`, `project_brief.pdf`, syllabus), asking "what's the final project about".
2. "can u build the project/agent? go for it".
3. Requested a complete repository in the brief's layout, allowed the tool to select the approach ("whatever wins", starting on Tier 1 with PPO), requested a fresh implementation, and chose the team name `noob_master`.

**Subsequent AI assistance:** OpenAI ChatGPT assisted with repository inspection, mathematical explanations, interpretation of existing results, Windows/Anaconda setup and troubleshooting, commands for the reduced evaluation protocol, descriptive-statistics checks, report-structure guidance and draft review, and the preparation of this updated README. Representative requests included checking/running the supplied code, providing copy-paste Anaconda Prompt instructions, rerunning the existing models without additional training, checking the resulting ZIP, and documenting how to reproduce the experiments. A separate expanded three-seed experiment runner was proposed, but the documented Windows evaluation used the original repository scripts instead.

The course permits AI-assisted code with disclosure, but requires the report text to be the student's own. This README documents coding and evaluation assistance; it does not certify the authorship of report prose. The student is responsible for ensuring that the final report and disclosure comply with the course policy and for being able to explain all submitted code and algorithms.

**Code adapted from the course arena:**

- `training/envs.py` follows `arena/tools/vs_env.py` and reimplements the pair-versus-opponent-pool wrapper as an SB3 vector environment.
- `training/export.py` and `teams/noob_master/agent.py` adapt the NumPy deployment approach from `arena/tools/export_team.py`.
- `training/bc.py` follows the behavior-cloning helpers in `arena/tools/solo.py` and uses `grid2v2.agents.ScriptedAgent` as teacher.
- `teams/noob_master/feats.py` calls the official `grid2v2.features.flatten`, `grid2v2.physics.simulate` and `grid2v2.physics.predict` helpers.

**External libraries:** NumPy, PyTorch, Stable-Baselines3, Gymnasium, PettingZoo, SuperSuit, Matplotlib, Pillow and imageio. The external official course arena remains unmodified and is obtained separately.

## 9. References

1. Ross, Gordon and Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS, 2011. https://proceedings.mlr.press/v15/ross11a.html
2. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. https://arxiv.org/abs/1707.06347
3. Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR, 2016. https://arxiv.org/abs/1506.02438
4. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR, 2021. https://jmlr.org/papers/v22/20-1364.html
5. Ng, Harada and Russell, *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*, ICML, 1999. https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf
6. Heinrich, Lanctot and Silver, *Fictitious Self-Play in Extensive-Form Games*, ICML, 2015. https://proceedings.mlr.press/v37/heinrich15.html (background for historical-opponent training; not an exact implementation of fictitious self-play).

## 10. Submission and reproduction notes

Use the verified Windows working copy to ensure `data/eval/` contains the three-series, ten-game report results rather than the older five-series final-team evaluation. Include the saved models, exported pool policies, training logs, figures, figure data and supplementary recordings. Preserve genuine Git history if available; do not create fictitious historical contributions. The original ZIP reviewed for this documentation contained no `.git` history. GitHub access is supplementary to the required MyCourses repository ZIP and report submission. Keep the official arena outside the submitted archive and grant the instructor access if the GitHub repository is private.
