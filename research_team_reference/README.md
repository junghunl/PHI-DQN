# PHI-DQN final experiments (v3)

Only the code the final experiments need, taken from TabPFN-RL-final (2026-11-27). A DQN student learns with a
TabPFN teacher that runs in-context fitted Q-iteration on the replay buffer; the student gets the teacher's action
ranking through a large-margin loss.

**Defaults = the final method** (`tabrl/config.py`): constant gate, warm start, K = 10 backups per teacher run, a run
every 500 steps, margin loss (weight 1, margin 0.8), clipped targets, one TabPFN (no double). Plain DQN: `conf/dqn.yaml`.
Checked against TabPFN-RL-final: v3 best = v2 `label.double=false` and v3 DQN = v2 DQN, identical evals, refits and
episodes (CartPole, 2,500 steps, seed 1).

| env file | env | budget | eval every |
|---|---|---|---|
| `conf/envs/icr_cartpole.yaml` | CartPole-v1, ICR-RL shaped reward | 50k | 500 |
| `conf/envs/icr_mountaincar.yaml` | MountainCar-v0, ICR-RL shaped reward | 50k | 500 |
| `conf/envs/icr_acrobot.yaml` | Acrobot-v1, ICR-RL shaped reward | 10k | 100 |
| `conf/envs/acrobot.yaml` | Acrobot-v1, original reward | 10k | 100 |
| `conf/envs/lunarlander.yaml` | LunarLander-v3, original reward, rl-zoo DQN | 100k | 1,000 |

Evaluation every 1% of the budget (10 greedy episodes, original reward); epsilon 0.95 -> 0.1 over 10% of the budget.

## Experiments (`conf/sweeps/final.yaml`, seeds 0-9, seed-major)

1. warm vs cold: original Acrobot, `best` vs `cold` (+ `dqn`)
2. TabPFN helps DQN: ICR envs, `best` vs `dqn`
3. TabPFN error control: all five settings, {margin, MSE 0.1} x {clip, no clip} = `best`, `margin_noclip`, `mse_clip`, `mse_noclip`

4. Adaptive guidance: all five settings, `adaptive`

```bash
setsid nohup scripts/queue_final.sh > results/queue_final.log 2>&1 < /dev/null &   # resumable
python -I tools/collect.py results /tmp/out                                          # dashboard JSON
```

Setup: as TabPFN-RL-final (Python 3.11, `requirements.txt`, TABPFN_TOKEN in `.env`, which is git-ignored).

### Adaptive guidance and transfer ablations

Adaptive guidance is evaluated on CartPole (shaped), MountainCar (shaped), Acrobot
(shaped and original), and LunarLander (original), with seeds 0–9. The gate uses
five evaluation episodes every 5% of training, halves the teacher weight on a
strict student win, and switches guidance off after three consecutive wins.

From this directory, run the complete team sweep (including the
LunarLander transfer variants in Table 2 and all five settings in Table 4):

```bash
python tools/sweep.py conf/sweeps/final.yaml --dry-run
python tools/sweep.py conf/sweeps/final.yaml --workers 4
```

For individual LunarLander variants (example seed 0; repeat for seeds 0–9):

```bash
python main.py -c conf/envs/lunarlander.yaml --run-dir results/final/lunarlander/best/s0 seed=0
python main.py -c conf/envs/lunarlander.yaml --run-dir results/final/lunarlander/margin_noclip/s0 seed=0 label.clip=false
python main.py -c conf/envs/lunarlander.yaml --run-dir results/final/lunarlander/mse_clip/s0 seed=0 'paths=[{name: mse, weight: 0.1}]'
python main.py -c conf/envs/lunarlander.yaml --run-dir results/final/lunarlander/mse_noclip/s0 seed=0 'paths=[{name: mse, weight: 0.1}]' label.clip=false
python main.py -c conf/envs/lunarlander.yaml --run-dir results/final/lunarlander/adaptive/s0 seed=0 gate.name=adaptive
```
