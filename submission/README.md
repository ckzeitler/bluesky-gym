# AI4REALNET competition submission

## Folders

| path | contents |
|---|---|
| `submission/report/` | `report.tex`, `report.pdf`, `figures/` |
| `submission/videos/` | `Shield_comparison.mp4`, `Distance_comparison.mp4`, `Single_Agent_Examples.mp4`, `Multi_agent_examples.mp4` |
| `submission/models/` | trained policies (`*.zip`), `SHA256SUMS` |
| `submission/results/single_agent/` | per-episode seed-42 CSVs, single-agent table |
| `submission/results/multi_agent/` | per-agent-episode seed-42 CSVs, multi-agent table |

## Setup

```bash
export PYTHONPATH=$PWD    # from the repository root
(cd submission/models && shasum -a 256 -c SHA256SUMS)
mkdir -p rerun/single_agent rerun/multi_agent rerun/figures
```

## Single-agent table

| row | models | CSVs |
|---|---|---|
| Direct-to-goal reference | — | `single_agent/neutral_base_sa.csv` |
| No safety layer, PPO | `ppo_base_shaped_seed{0,1,2}.zip` | `single_agent/noshield_ppo_seed{0,1,2}.csv` |
| No safety layer, SAC | `sac_base_shaped_chart_noshield_seed{0,1,2}.zip` | `single_agent/noshield_sac_seed{0,1,2}.csv` |
| Shield in action space, Euclidean reward | `sac_arcmask_pohull_wsa_pohull_seed{0,1,2}.zip` | `single_agent/pohull_seed{0,1,2}.csv` |
| Shield in action space, geodesic reward (final) | `sac_arcmask_pohull_geo6_wsa_geo6_seed{0,1,2}.zip` | `single_agent/geo6_seed{0,1,2}.csv` |

### Evaluation commands

```bash
# Direct-to-goal reference
python -u -m scripts.evaluate_competition --env sa \
    --out rerun/single_agent/neutral_base_sa.csv

# No safety layer, PPO (k = 0, 1, 2) -- launch line not recorded; reconstructed from the
# script interface and the env/model columns of the CSV. Scored with scripts.eval_competition_model
# at --eval-seed 42, not with scripts.evaluate_competition.
python -m scripts.eval_competition_model --env base_shaped --algo ppo \
    --model submission/models/ppo_base_shaped_seed{k} --eval-seed 42 --episodes 1000 \
    --out rerun/single_agent/noshield_ppo_seed{k}.csv

# No safety layer, SAC (k = 0, 1, 2)
python -u -m scripts.evaluate_competition --env sa --algo sac --sa-env-class base \
    --model submission/models/sac_base_shaped_chart_noshield_seed{k} \
    --out rerun/single_agent/noshield_sac_seed{k}.csv

# Shield in action space, Euclidean reward (k = 0, 1, 2)
python -u -m scripts.evaluate_competition --env sa --algo sac --sa-env-class arcmask_pohull \
    --model submission/models/sac_arcmask_pohull_wsa_pohull_seed{k} \
    --out rerun/single_agent/pohull_seed{k}.csv

# Shield in action space, geodesic reward -- final (k = 0)
python -m scripts.evaluate_competition --env sa --episodes 1000 --algo sac \
    --model submission/models/sac_arcmask_pohull_geo6_wsa_geo6_seed0 \
    --sa-env-class arcmask_pohull_geo6 --out rerun/single_agent/geo6_seed0.csv

# Shield in action space, geodesic reward -- final (k = 1, 2)
python -u -m scripts.evaluate_competition --env sa --algo sac --sa-env-class arcmask_pohull_geo6 \
    --model submission/models/sac_arcmask_pohull_geo6_wsa_geo6_seed{k} \
    --out rerun/single_agent/geo6_seed{k}.csv
```

## Multi-agent table

| row | models | CSVs |
|---|---|---|
| Direct-to-goal reference | — | `multi_agent/neutral_base.csv` |
| MAPPO, no shield | `ppo_ma_mappo_seed{0,1,2}.zip` | `multi_agent/mappo_seed{0,1,2}.csv` |
| Native SAC, shield | `ma_sac_arcmask_pohull_geo6_seed0_ckpt225k.zip` (2,250,000-step checkpoint) | `multi_agent/geo6_native_e2.csv` |
| Zero-shot transfer | `sac_arcmask_pohull_geo6_wsa_geo6_seed{0,1,2}.zip` | `multi_agent/geo6_transfer_seed{0,1,2}.csv` |

### Evaluation commands

```bash
# Direct-to-goal reference
python -m scripts.evaluate_competition --env ma \
    --out rerun/multi_agent/neutral_base.csv

# MAPPO, no shield (k = 0, 1, 2) -- launch line not recorded; reconstructed from the
# script interface and its logged output line.
python -m scripts.eval_zoo_mappo --model submission/models/ppo_ma_mappo_seed{k} \
    --episodes 1000 --out rerun/multi_agent/mappo_seed{k}.csv

# Native SAC, shield
python -m scripts.evaluate_competition --env ma --algo sac \
    --ma-env-class ma_arcmask_pohull_geo6 --ma-native \
    --model submission/models/ma_sac_arcmask_pohull_geo6_seed0_ckpt225k \
    --out rerun/multi_agent/geo6_native_e2.csv

# Zero-shot transfer (k = 0, 1, 2)
python -m scripts.evaluate_competition --env ma --algo sac \
    --ma-env-class ma_arcmask_pohull_geo6 --ma-transfer \
    --model submission/models/sac_arcmask_pohull_geo6_wsa_geo6_seed{k} \
    --out rerun/multi_agent/geo6_transfer_seed{k}.csv
```

## Training (single-agent)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# No safety layer, SAC (k = 0, 1, 2)
python -u -m scripts.train_competition_sac --env base_shaped --seed {k} --label chart_noshield \
    --timesteps 1000000 --buffer-size 1000000 --checkpoint-freq 250000 --torch-threads 1

# Shield in action space, Euclidean reward (k = 0)
python -m scripts.train_competition_sac --env arcmask_pohull --seed 0 --label wsa_pohull \
    --timesteps 1000000 --buffer-size 1000000 --checkpoint-freq 500000

# Shield in action space, Euclidean reward (k = 1, 2)
python -u -m scripts.train_competition_sac --env arcmask_pohull --seed {k} --label wsa_pohull \
    --timesteps 1000000 --buffer-size 1000000 --checkpoint-freq 500000 --torch-threads 1

# Shield in action space, geodesic reward -- final (k = 0)
python -m scripts.train_competition_sac --env arcmask_pohull_geo6 --seed 0 --label wsa_geo6 \
    --timesteps 1000000 --buffer-size 1000000 --checkpoint-freq 50000

# Shield in action space, geodesic reward -- final (k = 1, 2)
python -u -m scripts.train_competition_sac --env arcmask_pohull_geo6 \
    --seed {k} --timesteps 1000000 --label wsa_geo6 --checkpoint-freq 50000
```

## Report figures

```bash
# fig_shield_schematic, fig_train_final
# fig_train_final reads training logs that are not in this repository; from a clone its
# panels are empty, and submission/report/figures/fig_train_final.pdf is the figure of record.
python -m scripts.plot_report_figures --out rerun/figures
# fig3_euclid_vs_geodesic
python -m scripts.plot_geodesic_figures --out rerun/figures
# report
cd submission/report && pdflatex report.tex && pdflatex report.tex
```
