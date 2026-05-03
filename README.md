# cls_4top

Classification template for a 4-top same-sign multilepton analysis.

The default task is binary:

- `tttt`
- `background` from `ttW`, `ttZ`, `ttH`, and `ttbar`

The same configs also include a `process` class definition if you want five output classes.

## Input ROOT Files

The scanned files live under:

```text
workspace/4top_data/
```

The training configs read only files matching:

```text
*_ssml_events.root
```

This intentionally selects:

- `tttt_ssml_events.root`
- `ttW_ssml_events.root`
- `ttZ_ssml_events.root`
- `ttH_ssml_events.root`
- `ttbar_ssml_events.root`

and ignores the duplicate-looking `ssml_ttW.root_events.root`.

Each selected file has one TTree:

```text
events
```

The scanned tree has 121 branches. The useful reconstructed groups are:

- event weights and IDs: `weight`, `channelNumber`, `eventNumber`, `runNumber`
- scalar counts: `jet_n`, `lep_n`, `tau_n`, `photon_n`, `n_bjet_wp70`, `n_bjet_wp77`, `n_bjet_wp85`
- trigger and scale-factor branches
- reconstructed jets: `jet_pt`, `jet_eta`, `jet_phi`, `jet_e`, `jet_btag_quantile`, `jet_jvt`, `jet_fjvt`
- large-R jets, leptons, photons, taus
- MET: `met`, `met_phi`, `met_mpx`, `met_mpy`

Truth branches are present in the files, but this repository rejects `truth_*` branches for classification inputs. The current XGBoost and EveNet paths use reconstructed branches only.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the EveNet backend, install the optional EveNet package in the same environment:

```bash
python -m pip install -r requirements-evenet.txt
```

If `evenet-lite` is installed from a private source instead of PyPI, install that source package after the base requirements.

## Run XGBoost

The default config is `config_xgb.yaml`, so these are equivalent:

```bash
python main.py make-dataset
python main.py make-dataset --config config_xgb.yaml
```

Common commands:

```bash
python main.py make-dataset --config config_xgb.yaml
python main.py plot-inputs --config config_xgb.yaml
python main.py train --config config_xgb.yaml
python main.py evaluate --config config_xgb.yaml
```

Default outputs are written to:

```text
outputs/4top_ssml_xgboost/
```

The checked training run produced a validation macro AUC of about `0.944` with the example feature list. Treat that as a pipeline sanity check, not an optimized analysis result.

## Run EveNet

EveNet uses the same CLI with `config_evenet.yaml`:

```bash
python main.py make-dataset --config config_evenet.yaml
python main.py plot-inputs --config config_evenet.yaml
python main.py train --config config_evenet.yaml
```

Default outputs are written to:

```text
outputs/4top_ssml_evenet/
```

The EveNet input schema is fixed by `src/data/evenet_features.py`:

- particle tensor `x`: `energy`, `pt`, `eta`, `phi`, `isBTag`, `isLepton`, `Charge`
- mask tensor `x_mask`
- global tensor `globals`: `met`, `met_phi`, `nLepton`, `nbJet`, `nJet`, `HT`, `HT_lep`, `M_all`, `M_leps`, `M_bjets`

For these ntuples the default mapping is:

```yaml
model:
  backend: evenet
  params:
    input_branches:
      jets_pt: jet_pt
      jets_eta: jet_eta
      jets_phi: jet_phi
      jets_energy: jet_e
      jets_btag_quantile: jet_btag_quantile
      leptons_pt: lep_pt
      leptons_eta: lep_eta
      leptons_phi: lep_phi
      leptons_energy: lep_e
      leptons_type: lep_type
      leptons_charge: lep_charge
      nbjets: n_bjet_wp77
      njets: jet_n
      met: met
      met_phi: met_phi
```

Do not edit `dataset.features` for EveNet model inputs. Change `model.params.input_branches`, `max_particles`, or `btag_quantile_min` only when the ROOT branch names or object encoding changes.

## Config Files

There are two main configs:

- `config_xgb.yaml`: tabular XGBoost training. New users should start here.
- `config_evenet.yaml`: EveNet point-cloud training. Use this only when the EveNet environment is installed.

Both files have the same top-level structure. Relative paths are resolved from the directory where you run `python main.py ...`. If you run commands from the repository root, the default paths work as written.

### `run`

Controls run-level output and logging:

```yaml
run:
  output_dir: outputs/4top_ssml_xgboost
  logging_level: INFO
```

Change `output_dir` when you want to keep separate experiments. For example:

```yaml
run:
  output_dir: outputs/xgb_more_features_v1
```

The code writes config snapshots, dataset summaries, plots, model files, and metrics under this directory.

### `dataset`

Controls which ROOT files are read, which tree is used, which features enter the model, and which event selections are applied:

```yaml
dataset:
  root_dir: workspace/4top_data
  tree_name: events
  file_pattern: "*_ssml_events.root"
```

Usually you only change:

- `root_dir` if your ROOT files are somewhere else
- `file_pattern` if your filenames use a different naming convention
- `features` for XGBoost tabular inputs
- `training_selection` and `evaluation_selections` for event regions

Do not set `tree_name` to `reco`; these 4-top files use `events`.

### `dataset.features`

For XGBoost, this is the final ordered feature list passed to the model:

```yaml
dataset:
  features:
    - jet_n
    - lep_n
    - met
    - ht_jets
    - m_jj_12
```

Each entry must be either a scalar reconstructed ROOT branch or an engineered feature from `src/data/tabular_features.py`. Do not put raw vector branches such as `jet_pt` or `lep_pt` directly in this list; use engineered names like `jet1_pt`, `lep2_eta`, `m_j1l2`, or add a new engineered feature.

For EveNet, leave `dataset.features: []`. EveNet inputs come from `model.params.input_branches`.

### `dataset.training_selection`

This is the selection used to create the training and validation dataset:

```yaml
training_selection: "jet_n >= 6 and lep_n >= 2"
```

Selections use pandas-query syntax. Use `and`, `or`, `not`, comparison operators, and parentheses:

```yaml
training_selection: "jet_n >= 6 and lep_n >= 2 and met > 30"
```

For XGBoost, selections may use engineered tabular features if those features are available from `src/data/tabular_features.py`, for example:

```yaml
training_selection: "jet_n >= 6 and lep_n >= 2 and st > 800"
```

For EveNet, keep selections to direct scalar ROOT branches unless the feature is explicitly read elsewhere. EveNet does not use `dataset.features`.

### `dataset.evaluation_selections`

These are extra regions evaluated after training:

```yaml
evaluation_selections:
  baseline: "jet_n >= 6 and lep_n >= 2"
  high_btag: "jet_n >= 6 and lep_n >= 2 and n_bjet_wp77 >= 6"
  high_st: "jet_n >= 6 and lep_n >= 2 and st > 800"
```

The model is trained only on `training_selection`. Evaluation selections are for reporting metrics and plots in additional regions.

### `dataset.metadata`

This block maps filenames to samples and samples to training classes. The current filename regex expects names like `tttt_ssml_events.root`:

```yaml
filename_patterns:
  mc: "^(?P<process>tttt|ttW|ttZ|ttH|ttbar)_ssml_events\\.root$"
```

The `process` captured from the filename is mapped through `sample_rules`, then assigned to classes through `class_definitions`.

The default binary setup is:

```yaml
class_definitions:
  default:
    tttt:
      - tttt
    background:
      - ttW
      - ttZ
      - ttH
      - ttbar
active_class_definition: default
```

To train five process classes instead:

```yaml
dataset:
  metadata:
    active_class_definition: process
```

If you add a new sample file, update the filename regex, add a `sample_rules` entry, and assign that sample to a class.

### `weights`

Controls event weights used for metrics and model training:

```yaml
weights:
  branch: weight
  mode: zero_negative
```

`branch` must be a scalar branch in the ROOT tree. `mode` controls how negative weights are handled:

- `raw`: keep signed weights
- `abs`: use absolute values
- `zero_negative`: set negative weights to zero

For XGBoost, use `zero_negative` or `abs`; XGBoost does not accept negative sample weights.

The `training` sub-block can rebalance classes:

```yaml
training:
  class_balance_mode: equal
```

Useful values are:

- `none`: no additional class balancing
- `equal`: scale classes to equal total training weight
- `effective`: effective-number class weighting from event counts

### `split`

Controls the train/validation split:

```yaml
split:
  train_fraction: 0.7
  shuffle: true
  stratify: true
  random_seed: 42
```

Keep `stratify: true` for classification unless a class has too few events. Change `random_seed` when you want an independent split.

### `preprocessing`

Controls scalar feature cleaning for XGBoost:

```yaml
preprocessing:
  replace_infinite_with_nan: true
  missing_value_strategy: impute_median
  impute_strategy: median
```

Recommended first-use setting is `impute_median`, because leading-object or pairwise features can be missing when an event lacks enough objects. Use `drop` only when you intentionally want to remove rows with missing feature values.

EveNet skips this scalar preprocessing because its inputs are built directly from object collections.

### `model`

Controls which backend runs and the backend-specific hyperparameters.

For XGBoost:

```yaml
model:
  backend: xgboost
  artifact_name: model.json
  early_stopping_rounds: 25
  params:
    n_estimators: 400
    learning_rate: 0.05
    max_depth: 4
```

Most first changes should be made under `model.params`: `n_estimators`, `learning_rate`, `max_depth`, `subsample`, and `colsample_bytree`.

For EveNet:

```yaml
model:
  backend: evenet
  params:
    max_particles: 18
    btag_quantile_min: 1
    input_branches:
      jets_pt: jet_pt
      leptons_pt: lep_pt
```

Only change `input_branches` when your ntuple branch names change. Keep the EveNet feature schema fixed unless you are also changing the EveNet model code.

### `plots` And `evaluation`

`plots` controls histogram binning and Matplotlib style. The default percentile range is useful for avoiding long tails dominating input DQM plots:

```yaml
plots:
  input:
    bins: 40
    range_mode: percentile
    percentiles: [1.0, 99.0]
```

`evaluation` controls ROC averaging modes:

```yaml
evaluation:
  roc_average_modes:
    - macro
    - weighted
```

Most users can leave both blocks unchanged.

## Common Config Recipes

Change the input data directory:

```yaml
dataset:
  root_dir: /absolute/path/to/root/files
```

Write a new experiment without overwriting old outputs:

```yaml
run:
  output_dir: outputs/my_new_test
```

Train per-process classes instead of signal-vs-background:

```yaml
dataset:
  metadata:
    active_class_definition: process
```

Add one XGBoost feature:

```yaml
dataset:
  features:
    - jet_n
    - lep_n
    - met
    - ht_jets
    - m_jj_12
    - dr_j1l2
```

Tighten the training region:

```yaml
dataset:
  training_selection: "jet_n >= 7 and lep_n >= 2 and n_bjet_wp77 >= 5"
```

Disable class balancing:

```yaml
weights:
  training:
    class_balance_mode: none
```

## Config Checklist

Before launching a long training run, check:

- `dataset.root_dir` exists and contains the ROOT files.
- `dataset.file_pattern` matches only the files you want.
- `dataset.tree_name` is `events`.
- `weights.branch` is a scalar branch and is present in all selected files.
- XGBoost `dataset.features` contains no `truth_*` branches and no raw RVec branches.
- `training_selection` keeps events from every class.
- `run.output_dir` points to a new or intentionally reused output directory.

## Tabular Features

For XGBoost, `dataset.features` in `config_xgb.yaml` is the final model feature list. A feature can be either:

- a direct scalar ROOT branch, such as `jet_n`, `lep_n`, `met`, or `n_bjet_wp77`
- an engineered feature implemented in `src/data/tabular_features.py`

The current engineered examples include:

- leading objects sorted by pT: `jet1_pt`, `jet2_eta`, `jet4_btag_quantile`, `lep1_charge`, `lep2_type`
- event sums: `ht_jets`, `ht_leps`, `st`, `met_over_st`
- flavor/charge counts: `n_electrons`, `n_muons`, `lep_charge_sum`, `n_btag_quantile_ge3`
- pairwise kinematics: `m_jj_12`, `dr_jj_12`, `m_ll_12`, `m_j1l2`, `dr_j2l1`
- visible masses: `m_jets`, `m_leps`, `m_visible`

To modify the tabular inputs:

1. Edit `dataset.features` in `config_xgb.yaml`.
2. Use direct scalar reconstructed branches when possible.
3. Use existing engineered names from `src/data/tabular_features.py` for vector-derived quantities.
4. To add a new engineered feature, add its source branches in `tabular_feature_source_branches()` and its calculation in `_compute_feature()`.
5. Rerun `python main.py plot-inputs --config config_xgb.yaml` to check the distributions before training.

Selections can also use engineered tabular features in the XGBoost config. For example, `high_st` uses:

```yaml
high_st: "jet_n >= 6 and lep_n >= 2 and st > 800"
```

## Weights And Classes

The base event weight branch is:

```yaml
weights:
  branch: weight
  mode: zero_negative
```

`zero_negative` is used because XGBoost does not accept negative sample weights. The training config also applies equal class balancing after the train/validation split. Dataset summaries record the raw weighted yields, balancing multipliers, and final training-weight sums.

To switch from binary classification to per-process classification:

```yaml
dataset:
  metadata:
    active_class_definition: process
```

## Useful Outputs

Each run writes:

- `dataset/dataset_summary.{txt,json,yaml}`
- `plots/input_dqm/`
- `model/metadata.json` and model artifacts
- `plots/training_region/`
- `plots/evaluation_regions/`
- `metrics/metrics.{json,yaml}`

Use the generated `config_snapshot.yaml` in the output directory to record exactly what was trained.
