#!/bin/sh
# training/final_eval.sh - the evaluation behind the README tables (run from the repo root, arena/ in place).
set -e
python training/evaluate.py teams.noob_master --games 20 --series 5 --out data/eval/noob_master.json
for s in 0 1 2; do python training/evaluate.py pool.ppo_full_bc_s${s}_final --games 20 --series 3 --out data/eval/ppo_full_bc_s$s.json; done
python training/evaluate.py pool.bc_full --games 20 --series 3 --out data/eval/bc_only.json
python training/evaluate.py pool.ppo_full_scratch_s0_final --games 20 --series 3 --out data/eval/ppo_full_scratch_s0.json
python training/eval_checkpoints.py ppo_league_s0 --games 10
python training/round_robin.py
python training/plots.py --runs ppo_full_bc_s0,ppo_full_bc_s1,ppo_full_bc_s2 --scratch ppo_full_scratch_s0
