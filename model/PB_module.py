# Portions of this file are derived from TorchScale Github: https://github.com/microsoft/torchscale
# The original code is licensed under the MIT License.
# MIT License
# 
# Copyright (c) Microsoft Corporation.

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from transformers.utils import ModelOutput
from typing import List, Optional, Tuple, Union

from torchscale.architecture.encoder import Encoder, EncoderLayer
from torchscale.component.multiway_network import MultiwayWrapper, set_split_position
from torchscale.component.embedding import PositionalEmbedding

from transformers import EsmModel, EsmTokenizer, AutoConfig, EsmPreTrainedModel

import math
import os
from torchscale.architecture.config import EncoderConfig
from PB_encoder import Encoderth


@dataclass
class LMOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    # hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    # attentions: Optional[Tuple[torch.FloatTensor]] = None
    # multiway_split_position: Optional[int] = None


# Base ESM-2 (150M) model, shared with train.py through the ESM_MODEL environment variable
# (see the slurm scripts). from_pretrained() accepts either a HuggingFace Hub id (auto-downloaded),
# e.g. "facebook/esm2_t30_150M_UR50D", or a path to a locally downloaded model directory.
st_identifier = os.environ.get('ESM_MODEL', 'facebook/esm2_t30_150M_UR50D')
model_identifier = st_identifier
st_config = AutoConfig.from_pretrained(st_identifier)
config = AutoConfig.from_pretrained(model_identifier)
tokenizer_esm = EsmTokenizer.from_pretrained(model_identifier)


# BEiT3 multiway architecture
class BEiT3(nn.Module):
    def __init__(self, args, args1, config, **kwargs):
        super().__init__()
        self.args = args
        assert args.multiway
        assert args.vocab_size > 0
        assert not args.share_encoder_input_output_embed
        self.text_embed = EsmModel(config)
        self.vision_embed = EsmModel(st_config)
        embed_positions = MultiwayWrapper(
            args,
            PositionalEmbedding(args.max_source_positions, args.encoder_embed_dim),
            dim=1,
        )
        # transformer encoder
        self.encoder = Encoder(
            args,
            embed_tokens=None,
            embed_positions=embed_positions,
            output_projection=None,
            is_encoder_decoder=False,
        )
        self.encoder1 = Encoderth(
            args=args1,
            embed_tokens=None,
            output_projection=None,
            is_encoder_decoder=False,
        )

        self.encoder.apply(self._initialize_weights)
        self.encoder1.apply(self._initialize_weights)
        embed_positions.apply(self._initialize_weights)

    def _initialize_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            nn.init.constant_(m.bias, 0)

    def forward(
        self,
        textual_tokens=None,
        visual_tokens=None,
        text_padding_position=None,
        vision_masked_position=None,
    ):
        assert textual_tokens is not None or visual_tokens is not None

        if textual_tokens is None:
            x = self.vision_embed(visual_tokens, vision_masked_position).last_hidden_state
            encoder_padding_mask = vision_masked_position
            multiway_split_position = -1
        elif visual_tokens is None:
            x = self.text_embed(textual_tokens, text_padding_position).last_hidden_state
            encoder_padding_mask = text_padding_position
            multiway_split_position = 0
        else:
            x1 = self.vision_embed(visual_tokens, vision_masked_position).last_hidden_state
            multiway_split_position = x1.size(1)
            x2 = self.text_embed(textual_tokens, text_padding_position).last_hidden_state
            x = torch.cat([x1, x2], dim=1)

            encoder_padding_mask = torch.cat(
                [
                    vision_masked_position.bool(),
                    text_padding_position.bool(),
                ],
                dim=1,
            )

        encoder_padding_mask = torch.logical_not(encoder_padding_mask)

        encoder_out0 = self.encoder(
            src_tokens=None,
            encoder_padding_mask=encoder_padding_mask,
            token_embeddings=x,
            multiway_split_position=multiway_split_position,
        )
        encoder_out = self.encoder1(
            src_tokens=None,
            encoder_padding_mask=encoder_out0['encoder_padding_mask'],
            token_embeddings=encoder_out0['encoder_out'],
            multiway_split_position=multiway_split_position,
        )

        encoder_out["multiway_split_position"]=multiway_split_position
        return encoder_out


# Build the encoder config used to initialize BEiT3
def _get_base_config(
        drop_path_rate=0, checkpoint_activations=None, mlp_ratio=4, vocab_size=tokenizer_esm.vocab_size, **kwargs
):
    return EncoderConfig(
        vocab_size=vocab_size, multiway=True,
        layernorm_embedding=False, normalize_output=True, no_output_layer=True,
        drop_path_rate=drop_path_rate, encoder_embed_dim=config.hidden_size, encoder_attention_heads=16,
        encoder_ffn_embed_dim=int(config.hidden_size * mlp_ratio), encoder_layers=8,
        checkpoint_activations=checkpoint_activations, max_source_positions=1048,
        img_size=tokenizer_esm.vocab_size,
    )
def _get_large_config(
        drop_path_rate=0, checkpoint_activations=None, mlp_ratio=4, vocab_size=tokenizer_esm.vocab_size, **kwargs
):
    return EncoderConfig(
        vocab_size=vocab_size, multiway=True,
        layernorm_embedding=False, normalize_output=True, no_output_layer=True,
        drop_path_rate=drop_path_rate, encoder_embed_dim=config.hidden_size, encoder_attention_heads=16,
        encoder_ffn_embed_dim=int(config.hidden_size * mlp_ratio), encoder_layers=2,
        checkpoint_activations=checkpoint_activations, max_source_positions=1048,
        img_size=tokenizer_esm.vocab_size,
    )

# Copied from ESM Github: https://github.com/facebookresearch/esm
#
# Copyright (c) Meta Platforms, Inc. and affiliates
# License: MIT License
def gelu(x):
    """
    This is the gelu implementation from the original ESM repo. Using F.gelu yields subtly wrong results.
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

class EsmClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, num_labels, config):
        super().__init__()
        # The input is the concatenation of the visual and textual CLS tokens, hence 2*hidden_size
        self.dense = nn.Linear(2*config.hidden_size, 2*config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(2*config.hidden_size, num_labels)

    def forward(self, features, **kwargs):
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


def _pool_cls(outputs, image_len):
    """Pool the visual/textual CLS tokens into a single feature vector.

    Supports the multimodal case (both visual and textual tokens) as well as the
    text-only / vision-only cases by zero-padding the missing modality's CLS token.
    When both modalities are present (multiway_split_position == image_len) this is
    identical to the original ``torch.cat((out[:, 0], out[:, split]))`` behaviour, so
    all multimodal tasks reproduce exactly.
    """
    encoder_out = outputs["encoder_out"]
    multiway_split_position = outputs["multiway_split_position"]
    if multiway_split_position == image_len:
        cls = torch.cat((encoder_out[:, 0],                      # visual cls token
                         encoder_out[:, multiway_split_position]), dim=1)  # textual cls token
    elif multiway_split_position == 0:
        # only textual tokens present
        cls2 = encoder_out[:, 0]
        cls1 = torch.zeros_like(cls2)  # placeholder for missing visual cls
        cls = torch.cat((cls1, cls2), dim=1)
    elif multiway_split_position == -1:
        # only visual tokens present
        cls1 = encoder_out[:, 0]
        cls2 = torch.zeros_like(cls1)  # placeholder for missing textual cls
        cls = torch.cat((cls1, cls2), dim=1)
    else:
        raise ValueError("Mismatch between multiway_split_position and provided tokens.")
    return cls


class BEiT3ForRegression(EsmPreTrainedModel):
    def __init__(self, config,):
        super(BEiT3ForRegression, self).__init__(config)
        self.args = args
        self.num_labels=1
        self.beit3 = BEiT3(args,args1,config)
        self.head = EsmClassificationHead(self.num_labels, config)

    def forward(self, st_ids=None, input_ids=None, attention_mask=None, st_mask=None, labels: Optional[torch.LongTensor] = None,
                 return_dict: Optional[bool] = None,**kwargs) -> Union[Tuple, LMOutput]:
        image_len = st_ids.size(1) if st_ids is not None else 0  # handle case where st_ids is None
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.beit3(
            textual_tokens=input_ids,
            visual_tokens=st_ids,
            text_padding_position=attention_mask,
            vision_masked_position=st_mask,
        )
        cls = _pool_cls(outputs, image_len)
        prediction_scores = self.head(cls)

        loss_fct = nn.MSELoss()
        if labels is not None:
            labels = labels.to(prediction_scores.device)
            lm_loss = loss_fct(prediction_scores.view(-1), labels.view(-1))
            loss = lm_loss
        else:
            loss = None

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return LMOutput(
            loss=loss,
            logits=prediction_scores,
            # hidden_states=outputs["encoder_out"],
            # multiway_split_position=multiway_split_position,
        )

class BEiT3ForClassification(EsmPreTrainedModel):
    def __init__(self, config, num_labels, **kwargs):
        super(BEiT3ForClassification, self).__init__(config)
        self.num_labels = num_labels
        self.args = args
        self.beit3 = BEiT3(args,args1,config)
        self.head = EsmClassificationHead(self.num_labels, config)

    def forward(self, st_ids=None, input_ids=None, attention_mask=None, st_mask=None, labels: Optional[torch.LongTensor] = None,
                 return_dict: Optional[bool] = None,**kwargs) -> Union[Tuple, LMOutput]:
        image_len = st_ids.size(1) if st_ids is not None else 0  # handle case where st_ids is None
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.beit3(
            textual_tokens=input_ids,
            visual_tokens=st_ids,
            text_padding_position=attention_mask,
            vision_masked_position=st_mask,
        )
        cls = _pool_cls(outputs, image_len)
        logits = self.head(cls)

        loss_fct = nn.CrossEntropyLoss()
        if labels is not None:
            labels = labels.to(logits.device)
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1).long())
        else:
            loss = None

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return LMOutput(
            loss=loss,
            logits=logits,
            # hidden_states=outputs["encoder_out"],
            # multiway_split_position=multiway_split_position,
        )

class BEiT3ForMultilabel(EsmPreTrainedModel):
    def __init__(self, config, num_labels, **kwargs):
        super(BEiT3ForMultilabel, self).__init__(config)
        self.num_labels = num_labels
        self.args = args
        self.beit3 = BEiT3(args,args1,config)
        self.head = EsmClassificationHead(self.num_labels, config)

    def forward(self, st_ids=None, input_ids=None, attention_mask=None, st_mask=None, labels: Optional[torch.LongTensor] = None,
                 return_dict: Optional[bool] = None,**kwargs) -> Union[Tuple, LMOutput]:
        image_len = st_ids.size(1) if st_ids is not None else 0  # handle case where st_ids is None
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.beit3(
            textual_tokens=input_ids,
            visual_tokens=st_ids,
            text_padding_position=attention_mask,
            vision_masked_position=st_mask,
        )
        cls = _pool_cls(outputs, image_len)
        logits = self.head(cls)

        loss_fct = nn.BCEWithLogitsLoss()
        if labels is not None:
            labels = labels.to(logits.device)
            loss = loss_fct(logits.view(-1), labels.view(-1))
        else:
            loss = None

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return LMOutput(
            loss=loss,
            logits=logits,
            # hidden_states=outputs["encoder_out"],
            # multiway_split_position=multiway_split_position,
        )

class BEiT3ForTokenClass(EsmPreTrainedModel):
    def __init__(self, config, num_labels, **kwargs):
        super(BEiT3ForTokenClass, self).__init__(config)
        self.num_labels = num_labels
        self.args = args
        self.beit3 = BEiT3(args,args1,config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, self.num_labels)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = None,**kwargs
    ) -> Union[Tuple, LMOutput]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        image_len = 0

        outputs = self.beit3(
            textual_tokens=input_ids,
            visual_tokens=None,
            text_padding_position=attention_mask,
            vision_masked_position=None,
        )

        sequence_output = outputs["encoder_out"][:, image_len:]

        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()

            labels = labels.to(logits.device)
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return LMOutput(
            loss=loss,
            logits=logits,
            # hidden_states=outputs["encoder_out"],
            # attentions=outputs["encoder_padding_mask"],
        )

args = _get_base_config()
args1 = _get_large_config()


if __name__ == "__main__":
    args = _get_base_config()
    args1 = _get_large_config()
    # model = BEiT3Forxxx(args,args1)
