| team | series x games | vs random: W-D-L, goal diff/game (mean ± sd over series) | vs scripted: W-D-L, goal diff/game (mean ± sd over series) | vs scripted_box: W-D-L, goal diff/game (mean ± sd over series) | vs learned: W-D-L, goal diff/game (mean ± sd over series) |
|---|---|---|---|---|---|
| noob_master (final: BC -> PPO -> league) | 3 x 10 | 30-0-0, +17.17 ± 1.65 | 30-0-0, +8.80 ± 0.16 | 30-0-0, +8.30 ± 0.22 | 30-0-0, +18.07 ± 0.42 |
| BC -> PPO, seed 0 | 3 x 10 | 30-0-0, +19.03 ± 0.54 | 30-0-0, +8.13 ± 0.69 | 29-1-0, +6.70 ± 0.78 | 30-0-0, +18.17 ± 0.38 |
| BC -> PPO, seed 1 | 3 x 10 | 30-0-0, +19.03 ± 0.26 | 30-0-0, +7.90 ± 0.51 | 30-0-0, +7.57 ± 0.92 | 30-0-0, +18.07 ± 0.56 |
| BC -> PPO, seed 2 | 3 x 10 | 30-0-0, +18.40 ± 0.65 | 30-0-0, +7.83 ± 0.41 | 30-0-0, +6.07 ± 0.56 | 30-0-0, +18.00 ± 0.62 |
| BC only (cloned scripted) | 3 x 10 | 30-0-0, +15.40 ± 0.93 | 12-4-14, +0.00 ± 0.51 | 8-2-20, -1.87 ± 0.94 | 2-16-12, -0.47 ± 0.21 |
| PPO from scratch | 3 x 10 | 0-30-0, +0.00 ± 0.00 | 0-0-30, -3.80 ± 0.49 | 0-0-30, -10.20 ± 0.22 | 0-27-3, -0.13 ± 0.09 |

Round robin among our variants (20 games per pair; points = wins + draws/2, out of 100):

| team | points |
|---|---|
| noob_master (league) | 89 |
| bc+ppo s0 | 67 |
| bc+ppo s1 | 63.5 |
| bc+ppo s2 | 60 |
| bc only | 20 |
| ppo scratch | 0.5 |

| pair | W-D-L | goals |
|---|---|---|
| noob_master (league) vs bc+ppo s0 | 14-4-2 | 133-83 |
| noob_master (league) vs bc+ppo s1 | 15-2-3 | 145-98 |
| noob_master (league) vs bc+ppo s2 | 16-2-2 | 145-80 |
| noob_master (league) vs bc only | 20-0-0 | 162-12 |
| noob_master (league) vs ppo scratch | 20-0-0 | 213-0 |
| bc+ppo s0 vs bc+ppo s1 | 10-2-8 | 102-99 |
| bc+ppo s0 vs bc+ppo s2 | 11-2-7 | 102-101 |
| bc+ppo s0 vs bc only | 20-0-0 | 172-7 |
| bc+ppo s0 vs ppo scratch | 20-0-0 | 193-0 |
| bc+ppo s1 vs bc+ppo s2 | 9-3-8 | 97-99 |
| bc+ppo s1 vs bc only | 20-0-0 | 173-11 |
| bc+ppo s1 vs ppo scratch | 20-0-0 | 209-0 |
| bc+ppo s2 vs bc only | 20-0-0 | 149-9 |
| bc+ppo s2 vs ppo scratch | 19-1-0 | 192-0 |
| bc only vs ppo scratch | 20-0-0 | 111-0 |
