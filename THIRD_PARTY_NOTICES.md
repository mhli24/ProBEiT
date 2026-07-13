# Third-Party Notices

This document lists open-source components incorporated into or used by ProBEiT,
together with their licenses and the corresponding local files. ProBEiT's own code
is licensed under the MIT License (see `LICENSE` in the repository root). Third-party
components retain their original licenses as described below.

---

## 1. TorchScale / BEiT-3

- **Source:** https://github.com/microsoft/torchscale
- **License:** MIT License
- **Copyright:** Copyright (c) Microsoft Corporation

**Relationship:** Portions of the encoder and BEiT-3-style model code were derived from
TorchScale and modified for ProBEiT.


---

## 2. ESM / ESM-2

- **Source (code):** https://github.com/facebookresearch/esm
- **Source (ESM-2 model):** https://huggingface.co/facebook/esm2_t30_150M_UR50D
- **License:** MIT License
- **Copyright:** Copyright (c) Meta Platforms, Inc. and affiliates

**Relationship:** ESM-2 models and tokenizers are **loaded through** Hugging Face Transformers at runtime
  (not vendored in this repository). The `gelu` function was **adapted from** the original ESM repository.


---

## 3. Hugging Face Transformers

- **Source:** https://github.com/huggingface/transformers
- **License:** Apache License 2.0

**Relationship:** Runtime dependency used to load ESM-2 models, tokenizers, and the training stack.



---

## 4. TorchDrug

- **Source:** https://github.com/DeepGraphLearning/torchdrug
- **License:** Apache License 2.0
- **Copyright:** Copyright (c) 2021 MilaGraph

**Relationship:** The F1-max metric implementation was copied from TorchDrug
and modified for use.


---

## 5. SaProt

- **Source:** https://github.com/westlake-repl/SaProt
- **License:** MIT License
- **Copyright:** Copyright (c) 2023 westlake-repl

**Relationship:** The annotation-task evaluation workflow (F1 score with optimal threshold) was
  inspired by SaProt. The metric implementation itself derives from TorchDrug (see Section 4).



---

## 6. Hugging Face Evaluate (vendored)

- **Source:** https://github.com/huggingface/evaluate
- **License:** Apache License 2.0
- **Copyright:** Copyright 2020 The HuggingFace Evaluate Authors and the TensorFlow Datasets Authors
- **Vendored path:** `model/evaluate-main/`
- **Snapshot version:** `0.4.7.dev0` (see `model/evaluate-main/src/evaluate/__init__.py`)

**Relationship:** A snapshot of the Hugging Face `evaluate` library is bundled in this repository
for local metric loading. The upstream Apache-2.0 license, `AUTHORS` file, and per-file copyright
headers are preserved under `model/evaluate-main/`.


---

## Disclaimer

This notice is provided for engineering and open-source attribution purposes and does not
constitute legal advice. For commercial distribution or institutional compliance review,
consult your organization's legal or IP office.
