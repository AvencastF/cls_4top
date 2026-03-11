# hww_classification

Compact HWW multiclass training repository for ROOT ntuples.

Current default task:

- `ggF_HWW` vs `VBF_HWW` vs `Bkg`

User-facing files:

- [config.yaml](/Users/avencastmini/PycharmProjects/hww_classification/config.yaml)
- [main.py](/Users/avencastmini/PycharmProjects/hww_classification/main.py)
- [requirements.txt](/Users/avencastmini/PycharmProjects/hww_classification/requirements.txt)

Core code is under [src](/Users/avencastmini/PycharmProjects/hww_classification/src):

- `root_io/`: ROOT discovery, filename parsing, tree reading
- `data/`: labels, selections, weights, preprocessing, splitting
- `models/`: model interface plus XGBoost and EveNet backends
- `plotting/`: input DQM, score, and ROC plots
- `evaluation/`: metrics
- `train/`: training and evaluation orchestration

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No package installation is required.

## Data

Expected input directory:

```text
data/
```

The default tree name is `reco`. Files matching the configured `Data_*` pattern are ignored; the current workflow expects labelled MC files only.
Relative paths in [config.yaml](/Users/avencastmini/PycharmProjects/hww_classification/config.yaml) are resolved from the current working directory where you launch the command.

## Commands

```bash
python main.py make-dataset
python main.py plot-inputs
python main.py train
python main.py evaluate
```

Optional arguments:

```bash
python main.py train --config path/to/config.yaml
python main.py evaluate --config path/to/config.yaml --model-dir path/to/model
```

With the default config, run from [workspace](/Users/avencastmini/PycharmProjects/hww_classification/workspace) if you want inputs under `data/` and outputs under `outputs/` inside that directory.

## Config

Everything is in [config.yaml](/Users/avencastmini/PycharmProjects/hww_classification/config.yaml):

- input directory and tree
- feature list
- training and evaluation selections
- filename parsing and sample-to-class mapping
- weights
- split settings
- preprocessing
- backend-specific model hyperparameters
- XGBoost fit logging
- plotting
- output directory

Default class definition:

- `ggF`
- `VBF`
- `Bkg`

Alternative finer backgrounds are already defined in the same file:

```yaml
dataset:
  metadata:
    active_class_definition: fine_bkg
```

Selections use pandas-query-style expressions, for example:

```yaml
dataset:
  training_selection: "nJets_NOSYS >= 2"
  evaluation_selections:
    vbf_like: "nJets_NOSYS >= 2 and mjj_GeV_NOSYS > 400 and nBJets_90_NOSYS == 0"
```

Weights are built from `weight_total_NOSYS` plus optional per-sample, per-class, and training-only class-balance factors. The base-weight handling is configured with `weights.mode`:

- `raw`: keep the original sign
- `abs`: use `abs(weight_total_NOSYS)`
- `zero_negative`: set negative weights to `0`

`zero_negative` is the safe default for XGBoost training. The XGBoost path uses scalar branches only.

## EveNet

Set `model.backend: evenet` to switch the training path to `evenet-lite`. The CLI stays the same:

```yaml
model:
  backend: evenet
  artifact_name: best.ckpt
  params:
    epochs: 25
    batch_size: 512
    lr: 0.001
    auto_ddp: true
    cache_tensors: true
    pretrained: false
    early_stop_patience: 10
    use_wandb: false
```

For EveNet, `dataset.features` is optional and can be left empty. The backend builds inputs from vector ntuple branches directly.

The repo now carries the normalization checkpoint at [assets/evenet/normalization_pretrain.pt](/Users/avencastmini/PycharmProjects/hww_classification/assets/evenet/normalization_pretrain.pt), and the EveNet backend uses it by default.

If `model.params.cache_tensors: true`, the backend stores prepared EveNet split metadata plus processed `.pt` inputs under `run.output_dir/cache/evenet_inputs/`. Once the cache is complete for a command, later runs can skip ROOT reads entirely as long as the dataset selections, metadata mapping, split settings, EveNet input spec, and source ROOT files still match.

If `model.params.auto_ddp: true` and more than one CUDA GPU is visible on a single node, `train` auto-relaunches itself with `torchrun --standalone --nproc_per_node=<visible_gpus>`. The parent process first ensures the EveNet cache exists so the distributed workers load from cache instead of each rereading the ROOT files. Single-GPU and CPU runs are unchanged.

Default EveNet inputs are built from the current HWW ntuples with these branches:

- jets: `jets_pt_GeV_NOSYS`, `jets_eta_NOSYS`, `jets_phi_NOSYS`, `jets_E_GeV_NOSYS`
- leptons: `leps_tight_pt_GeV_NOSYS`, `leps_tight_eta_NOSYS`, `leps_tight_phi_NOSYS`, `leps_tight_E_GeV_NOSYS`, `leps_tight_pdg_NOSYS`
- globals: `nBJets_90_NOSYS`, `nJets_NOSYS`, `met_tight_significance_NOSYS`

These can be overridden with `model.params.input_branches`.

The current ntuples do not expose separate b-jet, tau, or MET-phi collections, so the default builder makes three HWW-specific approximations:

- b-jets are taken as the leading `nBJets_90_NOSYS` jets after sorting by `pt`
- taus are omitted
- `met_phi` is filled with `0.0`, and `met_tight_significance_NOSYS` is used as the available MET-like scalar

`plot-inputs` and `train` now generate EveNet input DQM plots from the actual backend inputs:

- `plots/input_dqm/x/`: flattened valid particle entries for each `x` feature
- `plots/input_dqm/globals/`: per-event global inputs

Training-only class balancing is controlled by `weights.training.class_balance_mode`:

- `none`: keep the configured `training_weight` as-is
- `equal`: scale each class to the class with the largest pre-balance training-weight sum
- `effective`: use effective-number class weights computed from the training event counts per class

This balancing is computed from the training split only. `equal` uses the pre-balance `training_weight` sums per class as the reference; `effective` uses the training event counts per class. The dataset summary stores the mode, reference basis, reference values by class, per-class multipliers, and training-weight sums before and after balancing.
The saved metrics and model metadata also include explicit `training_weights` and `class_balance` sections so you can inspect the effective balanced factor for each class.

## Outputs

Default output directory:

```text
outputs/hww_ggf_vbf_bkg_xgboost/
```

Saved artifacts include:

- config snapshots
- dataset summaries
- input DQM plots
- saved model and metadata
- training-region score plots
- training-region ROC plots with train solid and validation dashed
- training-region weighted confusion matrices
- per-evaluation-region score, ROC, and confusion plots
- metrics in JSON and YAML

## Extending

To add another backend, implement the interface in [src/models/base.py](/Users/avencastmini/PycharmProjects/hww_classification/src/models/base.py) and register it in [src/models/__init__.py](/Users/avencastmini/PycharmProjects/hww_classification/src/models/__init__.py).
