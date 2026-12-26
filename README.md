# PHI-DQN: Progressive-Horizon In-Context Fitted Q-Iteration for Deep Q-Network

Junghun Lee, Minseo Kim, Yujeong Han

## Source layout

- `research_team_reference`: PHI-DQN, adaptive guidance, DQN, ablations, paper data and plotting.
- `research_baselines_v2`: PPO, TRPO, ICR-RL training and diagnostic scripts.
- `ICR_Figure2_Server_Kit_v2/matched`: ICR-RL agent, reward functions and unit tests.

## Setup

Use Python 3.11. Install the team dependencies from `research_team_reference/requirements.txt` in a dedicated environment. Configure `TABPFN_TOKEN` using the team `.env.example`. For baseline experiments use a separate environment with `requirements-baselines.txt` and the TabPFN v2 regressor checkpoint at `~/.cache/tabpfn/tabpfn-v2-regressor.ckpt`. Select one CUDA device for ICR-RL.

## Team experiments

```bash
cd research_team_reference
python main.py -c conf/envs/icr_cartpole.yaml --run-dir results/example seed=0
python main.py -c conf/envs/icr_cartpole.yaml -c conf/dqn.yaml --run-dir results/dqn seed=0
python main.py -c conf/envs/lunarlander.yaml --run-dir results/adaptive gate.name=adaptive seed=0
python tools/sweep.py conf/sweeps/final.yaml --dry-run
```


### Adaptive guidance and transfer ablations

Adaptive guidance is evaluated on CartPole (shaped), MountainCar (shaped), Acrobot
(shaped and original), and LunarLander (original), with seeds 0–9. The gate uses
five evaluation episodes every 5% of training, halves the teacher weight on a
strict student win, and switches guidance off after three consecutive wins.

From `research_team_reference`, run the complete team sweep (including the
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

## Baselines

From the package root:

```bash
python research_baselines_v2/train_policy_baseline.py --env CartPole-v1 --method PPO --seed 0
CUDA_VISIBLE_DEVICES=0 python research_baselines_v2/train_icr_baseline.py --env CartPole-v1 --seed 0
python research_baselines_v2/generate_probe_states.py
python ICR_Figure2_Server_Kit_v2/matched/test_agent.py
```

Use `train_policy_original.py` and `train_icr_original.py` for original-reward Acrobot; use the LunarLander-specific trainers for LunarLander. The Figure 3 trainer is `train_icr_acrobot_fig3.py`.

## Paper figures and tables

```bash
python research_team_reference/paper_figures/figures/make_experiment_figures.py research_team_reference/paper_figures/data
```

The consolidated per-seed CSVs and paper outputs are in `research_team_reference/paper_figures`.
