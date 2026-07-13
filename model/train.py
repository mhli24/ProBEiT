import torch
import datasets
import torch.nn as nn
from datasets import Dataset
from transformers import AutoTokenizer, AutoConfig, TrainingArguments, Trainer, HfArgumentParser
from dataclasses import dataclass, field
import numpy as np
import random
import PB_module
import os
import sys

# The `evaluate` library is bundled in this repo at model/evaluate-main. Resolve it relative to
# this file so the project is self-contained and runs from any working directory.
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_EVALUATE_DIR = os.path.join(_MODEL_DIR, 'evaluate-main')
sys.path.insert(0, os.path.join(_EVALUATE_DIR, 'src'))  # load module.py / loading.py from the bundled evaluate package
from evaluate import load


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU setups
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


''' ddp_setting '''
local_rank = int(os.environ["LOCAL_RANK"])
torch.distributed.init_process_group(backend='nccl')
device = torch.device('cuda:{}'.format(local_rank))
''' ddp_setting '''

# Base ESM-2 (150M) model. Set via the ESM_MODEL environment variable (see the slurm scripts).
# from_pretrained() transparently accepts either a HuggingFace Hub id (auto-downloaded),
# e.g. "facebook/esm2_t30_150M_UR50D", or a path to a locally downloaded model directory.
model_identifier = os.environ.get('ESM_MODEL', 'facebook/esm2_t30_150M_UR50D')
config = AutoConfig.from_pretrained(model_identifier)
tokenizer_esm = AutoTokenizer.from_pretrained(model_identifier)


@dataclass
class FinetuneArguments:
    # Placeholder defaults; the slurm scripts override these with paths inside the repo
    # (data/<task>/... for datasets and model/model_parameters/... for the pretrained weights).
    dataset_path: str = field(default="data/trainset.json")
    validset_path: str = field(default="data/validset.json")
    testset_path: str = field(default="data/testset.json")
    model_path: str = field(default="model/model_parameters/model.pth")
    task: str = field(default="regression")          # regression | classification | annotation
    num_labels: int = field(default=2)               # number of classes for classification / annotation (unused for regression)
    # Random seed for (kaiming) weight initialization. The training randomness of the
    # HuggingFace Trainer (shuffling/dropout) is controlled by TrainingArguments.seed (--seed);
    # set both to the same value for full reproducibility. All experiments use 20240808.
    init_seed: int = field(default=20240808)


class ModifiedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        pred_outputs = model(**inputs)
        if return_outputs==False:
            return pred_outputs.loss
        else:
            return (pred_outputs.loss, pred_outputs)


def loadmetric(task):
    if task == 'classification':
        metric = load(os.path.join(_EVALUATE_DIR, "metrics", "accuracy"))
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            labels = labels.reshape((-1,))
            predictions = np.argmax(predictions, axis=1)
            predictions = predictions.reshape((-1,))
            predictions = predictions[labels!=-100]
            labels = labels[labels!=-100]
            return metric.compute(predictions=predictions, references=labels)
    if task == 'regression':
        metric = load(os.path.join(_EVALUATE_DIR, "metrics", "spearmanr"))
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            return metric.compute(predictions=predictions, references=labels)

    # Derived from Saprot Github: https://github.com/westlake-repl/SaProt/
    # 
    # Copyright (c) 2023 westlake-repl
    # License: MIT License
    #
    # Inspired by Saprot, we use the F1 score with the optimal threshold for the annotation task. 
    if task == 'annotation':
        def compute_metrics(eval_pred):
            pred, target = eval_pred
            pred, target = torch.tensor(pred).squeeze(), torch.tensor(target).squeeze()

            # Copied from TorchDrug Github: https://github.com/DeepGraphLearning/torchdrug
            #
            # Copyright (c) 2021 MilaGraph
            # License: Apache-2.0
            """
                F1 score with the optimal threshold, Copied from TorchDrug.

                This function first enumerates all possible thresholds for deciding positive and negative
                samples, and then pick the threshold with the maximal F1 score.

                Parameters:
                    pred (Tensor): predictions of shape :math:`(B, N)`
                    target (Tensor): binary targets of shape :math:`(B, N)`
            """

            order = pred.argsort(descending=True, dim=1)
            target = target.gather(1, order)
            precision = target.cumsum(1) / torch.ones_like(target).cumsum(1)
            recall = target.cumsum(1) / (target.sum(1, keepdim=True) + 1e-10)
            is_start = torch.zeros_like(target).bool()
            is_start[:, 0] = 1
            is_start = torch.scatter(is_start, 1, order, is_start)

            all_order = pred.flatten().argsort(descending=True)
            order = order + torch.arange(order.shape[0], device=order.device).unsqueeze(1) * order.shape[1]
            order = order.flatten()
            inv_order = torch.zeros_like(order)
            inv_order[order] = torch.arange(order.shape[0], device=order.device)
            is_start = is_start.flatten()[all_order]
            all_order = inv_order[all_order]
            precision = precision.flatten()
            recall = recall.flatten()
            all_precision = precision[all_order] - \
                            torch.where(is_start, torch.zeros_like(precision), precision[all_order - 1])
            all_precision = all_precision.cumsum(0) / is_start.cumsum(0)
            all_recall = recall[all_order] - \
                        torch.where(is_start, torch.zeros_like(recall), recall[all_order - 1])
            all_recall = all_recall.cumsum(0) / pred.shape[0]
            all_f1 = 2 * all_precision * all_recall / (all_precision + all_recall + 1e-10)
            return {"fmax":all_f1.max()}
    return compute_metrics


def data_collator(features: list) -> dict:
    aafeatures = [{'input_ids':feature['input_ids'],'attention_mask':feature['attention_mask']} for feature in features]
    stfeatures = [{'input_ids':feature['st_ids'],'attention_mask':feature['st_mask']} for feature in features]

    aabatch = tokenizer_esm.pad(aafeatures,padding=True,max_length=None,pad_to_multiple_of=None,return_tensors="pt",)
    stbatch = tokenizer_esm.pad(stfeatures,padding=True,max_length=None,pad_to_multiple_of=None,return_tensors="pt",)

    label = torch.FloatTensor([feature["labels"] for feature in features]).unsqueeze(1)

    pair_features= {'labels':label,'input_ids':aabatch['input_ids'],'attention_mask':aabatch['attention_mask'],
                    'st_ids':stbatch['input_ids'],'st_mask':stbatch['attention_mask'],}
    return pair_features


def loaddataset(trian_data_files,valid_data_files,test_data_files):
    #get data
    dataset = datasets.load_dataset('json', data_files=trian_data_files)
    dataset = dataset['train']
    am = dataset['aa_seq']
    st = dataset['st_seq']
    label = dataset['label']
    validset = datasets.load_dataset('json', data_files=valid_data_files)
    validset = validset['train']
    validam = validset['aa_seq']
    validst = validset['st_seq']
    validlabel = validset['label']
    testset = datasets.load_dataset('json', data_files=test_data_files)
    testset = testset['train']
    testam = testset['aa_seq']
    testst = testset['st_seq']
    testlabel = testset['label']
    #get dataset
    st_ids = tokenizer_esm(st,add_special_tokens=True)
    am_ids = tokenizer_esm(am,add_special_tokens=True)
    train_dataset = Dataset.from_dict(am_ids)
    train_dataset = train_dataset.add_column("st_ids", st_ids.input_ids)
    train_dataset = train_dataset.add_column("st_mask", st_ids.attention_mask)
    train_dataset = train_dataset.add_column("labels", label)
    validst_ids = tokenizer_esm(validst,add_special_tokens=True)
    validam_ids = tokenizer_esm(validam,add_special_tokens=True)
    valid_dataset = Dataset.from_dict(validam_ids)
    valid_dataset = valid_dataset.add_column("st_ids", validst_ids.input_ids)
    valid_dataset = valid_dataset.add_column("st_mask", validst_ids.attention_mask)
    valid_dataset = valid_dataset.add_column("labels", validlabel)
    testst_ids = tokenizer_esm(testst,add_special_tokens=True)
    testam_ids = tokenizer_esm(testam,add_special_tokens=True)
    test_dataset = Dataset.from_dict(testam_ids)
    test_dataset = test_dataset.add_column("st_ids", testst_ids.input_ids)
    test_dataset = test_dataset.add_column("st_mask", testst_ids.attention_mask)
    test_dataset = test_dataset.add_column("labels", testlabel)

    print("train_dataset:",train_dataset)
    print("valid_dataset:",valid_dataset)
    print("test_dataset:",test_dataset)
    return train_dataset, valid_dataset, test_dataset


def loadmodel(task:str, num_labels:int = 0):
    if task in ('classification', 'annotation') and num_labels <= 0:
        raise ValueError(
            f"task='{task}' requires --num_labels > 0 (got {num_labels})."
            f" Use --num_labels 2 for the binary classification tasks (DeepLoc/Binding/Solubility),"
            f" and the matching class count for EC annotation (585).")
    if task == 'classification':
        model=PB_module.BEiT3ForClassification(config,num_labels=num_labels)
    if task == 'regression':
        model=PB_module.BEiT3ForRegression(config)
    if task == 'annotation':
        model=PB_module.BEiT3ForMultilabel(config,num_labels=num_labels)
    return model


def main():
    finetune_args, training_args = HfArgumentParser(
        (FinetuneArguments, TrainingArguments)
    ).parse_args_into_dataclasses()

    # Set the weight-initialization seed -- must run before building the model (loadmodel).
    # Nothing consumes random numbers before this point, so it matches the module-level
    # set_seed used in the original scripts and reproduces each task's initial weights
    # (and thus its results) under the same seed.
    set_seed(finetune_args.init_seed)

    model = loadmodel(finetune_args.task, num_labels=finetune_args.num_labels)
    model = model.to(device)
    model_state = model.state_dict()

    state_dict = torch.load(f'{finetune_args.model_path}', map_location='cuda:0')
    print(f"Loading pretrained model parameters: {finetune_args.model_path}...... ")
    # Load only pretrained parameters whose name and shape both match (the task head dim
    # varies per task, so the shape check keeps this generic across all three tasks).
    matched_state_dict = {k: v for k, v in state_dict.items()
                          if k in model_state and (v.shape == model_state[k].shape)}
    model.load_state_dict(matched_state_dict, strict=False)
    #Model loading
    model.is_parallelizable = True
    model.model_parallel = True

    train_dataset,valid_dataset,test_dataset = loaddataset(
        finetune_args.dataset_path,finetune_args.validset_path,finetune_args.testset_path,)

    compute_metrics=loadmetric(finetune_args.task)

    trainer = ModifiedTrainer(
        model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer_esm,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )

    trainer.train(resume_from_checkpoint=False)
    score = trainer.predict(test_dataset)
    print('score:',score.metrics)
    # Save the fine-tuned model parameters
    state_dict = model.state_dict()
    PATH = "model.pth"
    torch.save(state_dict, f'{training_args.output_dir}/{PATH}')


if __name__ == "__main__":
    main()
