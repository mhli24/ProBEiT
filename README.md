# ProBEiT

ProBEiT is a multimodal protein representation model that jointly encodes amino-acid
sequences and tokenized structural information. It uses two ESM-2 streams followed by a
BEiT3-style multiway encoder and task-specific heads for protein
property prediction and functional annotation.

This repository contains the training/evaluation code, example dataset splits, a vendored
copy of the Hugging Face `evaluate` library, and SLURM launch scripts for the three
supported task types (regression, classification, multi-label annotation).


## Architecture

![ProBEiT framework](image/Framework.png)

Each example provides two aligned inputs:

- `aa_seq`: amino-acid sequence tokens.
- `st_seq`: discrete structural tokens aligned to the sequence.

Both streams are embedded by ESM-2 backbones, fused by a TorchScale BEiT3-style multiway
encoder, and passed to a downstream head. The model class is selected from the task:

| `--task`         | Model class (in `model/PB_module.py`) | Loss            | Metric      |
| ---------------- | ------------------------------------- | --------------- | ----------- |
| `regression`     | `BEiT3ForRegression`                  | MSE             | `spearmanr` |
| `classification` | `BEiT3ForClassification`              | Cross-entropy   | `accuracy`  |
| `annotation`     | `BEiT3ForMultilabel`                  | BCE-with-logits | `fmax`      |

## Repository Layout

```text
.
├── README.md
├── environment.yml                       # Conda environment specification (env name: pb)
├── slurm_train_regression_multiGPU.sh    # Multi-GPU (8) regression finetuning
├── slurm_train_regression_singleGPU.sh   # Single-GPU regression finetuning
├── data/                                 # Example train/valid/test splits (see Data Format)
│   ├── Thermostability/                  # Regression
│   ├── Stability/                        # Regression
│   ├── DeepLoc/                          # Binary classification
│   ├── Binding/                          # Binary classification
│   ├── Solubility/                       # Binary classification
│   └── EC/                               # Multi-label annotation
├── image/Framework.png                   # Architecture figure
└── model/
    ├── train.py                          # Training / evaluation entry point
    ├── PB_module.py                      # Model definition and task heads
    ├── PB_encoder.py                     # Custom TorchScale encoder block
    ├── model_parameters/                 # Place the pretrained ProBEiT checkpoint (model.pth) here
    └── evaluate-main/                    # Vendored Hugging Face `evaluate` snapshot
```

## Requirements

- Linux with a CUDA-capable GPU
- Conda (Miniconda/Anaconda)
- The pinned stack is installed from `environment.yml` and includes, among others:
  Python 3.9, PyTorch 2.1 (CUDA 12.1 wheels), `transformers==4.45.2`, `datasets`,
  `torchscale==0.2.0`, `fairscale`, and `accelerate`.

The SLURM scripts assume a GPU partition named `gpu`. If your cluster uses a different
name, edit the `#SBATCH --partition` line in each script.

## Installation (conda)

Only a conda environment file is provided.

```bash
conda env create -f environment.yml
conda activate pb
```

The environment is named **`pb`** (this is the name the SLURM scripts activate). Note that
`environment.yml` lists Tsinghua (TUNA) mirror channels first; remove or replace those
channel lines if the mirrors are not reachable from your network.

## Model Checkpoints

### ESM-2 backbone

ProBEiT initializes its two backbones and the tokenizer from an ESM-2 (150M) checkpoint.
The checkpoint is selected through the `ESM_MODEL` environment variable, which the SLURM
scripts export. `transformers.from_pretrained` accepts either form:

```bash
# Hugging Face Hub id (auto-downloaded on first use, default in the scripts):
export ESM_MODEL=facebook/esm2_t30_150M_UR50D

# or a local directory containing the ESM model files:
export ESM_MODEL=/path/to/your/esm2_150M
```

If `ESM_MODEL` is unset, the code falls back to `facebook/esm2_t30_150M_UR50D`.

### ProBEiT checkpoint

Training loads a pretrained ProBEiT state dict from `--model_path` (default
`model/model_parameters/model.pth`) and copies over every parameter whose name and shape
match the current task model. **This checkpoint is required**: the path is loaded with
`torch.load`, so a missing file will raise an error. Place the released weights at:

```text
model/model_parameters/model.pth
```

or pass another location with `--model_path`. The model parameters can be acquired at Zenodo (https://doi.org/10.5281/zenodo.20935926). 

## Data Format

Datasets are loaded with `datasets.load_dataset('json', ...)`. Each split is a JSON file
whose records contain:

| Field    | Description                                                                  |
| -------- | ---------------------------------------------------------------------------- |
| `aa_seq` | Amino-acid sequence (string).                                                |
| `st_seq` | Discrete structure-token sequence aligned to `aa_seq` (string).              |
| `label`  | Regression target (float), class id (int), or multi-hot vector (annotation). |

Each task folder under `data/` contains `train.json`, `valid.json`, and `test.json`. The
bundled tasks and the arguments they expect:

| Folder                  | `--task`         | `--num_labels` | Metric      |
| ----------------------- | ---------------- | -------------- | ----------- |
| `data/Thermostability/` | `regression`     | —              | `spearmanr` |
| `data/Stability/`       | `regression`     | —              | `spearmanr` |
| `data/DeepLoc/`         | `classification` | `2`            | `accuracy`  |
| `data/Binding/`         | `classification` | `2`            | `accuracy`  |
| `data/Solubility/`      | `classification` | `2`            | `accuracy`  |
| `data/EC/`              | `annotation`     | `585`          | `fmax`      |


Please download the complete datasets from Zenodo (https://doi.org/10.5281/zenodo.20935926). This repository only provides the data in `data/Thermostability` as an example.

## Running

`model/train.py` initializes a `torch.distributed` process group at import time and reads
`LOCAL_RANK`, so it must always be launched with `torchrun` — even on a single GPU. A plain
`python model/train.py` will fail. All paths in the scripts are relative to the repository
root, so **submit the jobs from the repository root.**

### Multi-GPU (8 GPUs)

```bash
sbatch slurm_train_regression_multiGPU.sh        # regression       (data/Thermostability)
```

### Single GPU

```bash
sbatch slurm_train_regression_singleGPU.sh
```

The single-GPU scripts request `--gres=gpu:1` and launch `torchrun --nproc_per_node=1`.
They write to separate `output_dir`s (suffixed `_singleGPU`) so they do not clobber the
multi-GPU outputs.

### Switching datasets within a task type

Each script targets one representative split. To run another split of the same task type,
change the three `--dataset_path/--validset_path/--testset_path` lines:

- Regression: `data/Thermostability` ↔ `data/Stability`.
- Classification: `data/DeepLoc` ↔ `data/Binding` ↔ `data/Solubility` (all `--num_labels 2`).

### Running without SLURM

You can run the same commands interactively by executing the `torchrun ...` line from any
script directly (after `conda activate pb` and exporting `ESM_MODEL`), from the repository
root.


> Note on batch size: the multi-GPU scripts use 8 GPUs, so the effective global batch size
> is `8 × per_device_train_batch_size × gradient_accumulation_steps`. A single GPU yields a
> smaller global batch, so single-GPU metrics may differ slightly. To match the 8-GPU
> global batch on one GPU, raise `--gradient_accumulation_steps` accordingly (e.g. to `8`).

## Outputs

During and after a run, `train.py`:

1. prints the loaded `train`/`valid`/`test` dataset summaries,
2. evaluates on the validation split each epoch,
3. runs prediction on the test split and prints the test metrics (`score: ...`),
4. saves the final model state dict as `model.pth` inside `--output_dir`.


## Troubleshooting


### 1. ESM checkpoint cannot be found

Check that `ESM_MODEL` points to either:

- a valid Hugging Face model id, such as `facebook/esm2_t30_150M_UR50D`, or
- a local directory visible from the compute node, such as `/export/data/protein/EsmModels/esm2_150M/`.

### 2. Transformers warning about `evaluation_strategy`

Use `--eval_strategy epoch`. The provided commands and scripts already use the new argument name.

### 3. Long or cancelled SLURM jobs

The training run can be long, especially on older kernels or slow storage. If a job is cancelled without a Python traceback, inspect the SLURM scheduler state and the `.err` file first.

## Citation

If you use this code or ProBEiT in your work, please cite the paper. BibTeX will be added after publication.

## Acknowledgements

- Portions of this code were adapted from [TorchScale](https://github.com/microsoft/torchscale) (MIT), [ESM](https://github.com/facebookresearch/esm) (MIT), and [TorchDrug](https://github.com/DeepGraphLearning/torchdrug) (Apache-2.0).
- ESM-2 is loaded via Hugging Face Transformers; Evaluate is vendored under `model/evaluate-main/`.
- See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.