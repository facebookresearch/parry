# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import math

import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig
from verl.workers.utils.padding import no_padding_2_padding


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


_KL_REFERENCE_COMPONENT_NAMES = {
    "base_log_prob": "base_drift",
    "ref_log_prob": "ref_drift",
}


def _validate_kl_loss_coef(value, *, name: str) -> float:
    try:
        coefficient = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}") from exc
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return coefficient


def resolve_ppo_kl_settings(config: ActorConfig, data: TensorDict) -> tuple[float, str]:
    """Resolve role-specific PPO KL settings carried as scalar batch metadata."""
    kl_loss_coef = _validate_kl_loss_coef(
        tu.get_non_tensor_data(data, "kl_loss_coef", config.kl_loss_coef),
        name="kl_loss_coef",
    )
    kl_ref_key = tu.get_non_tensor_data(data, "kl_ref_key", "ref_log_prob")
    if kl_ref_key not in _KL_REFERENCE_COMPONENT_NAMES:
        raise ValueError(f"Unsupported PPO KL reference {kl_ref_key!r}")
    return kl_loss_coef, kl_ref_key


def resolve_ppo_aux_kl_settings(data: TensorDict, *, primary_ref_key: str) -> tuple[float, str] | None:
    """Resolve an optional second PPO KL term carried as scalar batch metadata."""
    aux_kl_ref_key = tu.get_non_tensor_data(data, "aux_kl_ref_key", None)
    aux_kl_loss_coef = tu.get_non_tensor_data(data, "aux_kl_loss_coef", None)
    if (aux_kl_ref_key is None) != (aux_kl_loss_coef is None):
        raise ValueError("aux_kl_ref_key and aux_kl_loss_coef must be provided together")
    if aux_kl_ref_key is None:
        return None
    if aux_kl_ref_key not in _KL_REFERENCE_COMPONENT_NAMES:
        raise ValueError(f"Unsupported auxiliary PPO KL reference {aux_kl_ref_key!r}")
    if aux_kl_ref_key == primary_ref_key:
        raise ValueError("Auxiliary PPO KL reference must differ from the primary PPO KL reference")
    coefficient = _validate_kl_loss_coef(aux_kl_loss_coef, name="aux_kl_loss_coef")
    return coefficient, aux_kl_ref_key


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    # select fields and convert to padded tensor
    kl_loss_coef, kl_ref_key = resolve_ppo_kl_settings(config, data)
    aux_kl_settings = resolve_ppo_aux_kl_settings(data, primary_ref_key=kl_ref_key)
    kl_terms = [(kl_loss_coef, kl_ref_key)]
    if aux_kl_settings is not None:
        kl_terms.append(aux_kl_settings)
    fields = ["response_mask", "old_log_probs", "advantages"]
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    if "base_log_prob" in data:
        fields.append("base_log_prob")
    data = data.select(*fields).to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    pg_loss, pg_metrics = policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=rollout_is_weights,
    )

    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens
    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower
    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        kl_components = []
        total_weighted_kl_loss = None
        for term_coef, term_ref_key in kl_terms:
            if term_ref_key not in data:
                raise KeyError(f"Configured KL reference {term_ref_key!r} is missing from the PPO batch")
            kld = kl_penalty(
                logprob=log_prob,
                ref_logprob=data[term_ref_key],
                kl_penalty=config.kl_loss_type,
            )
            term_loss = agg_loss(
                loss_mat=kld,
                loss_mask=response_mask,
                loss_agg_mode=config.loss_agg_mode,
                **config.global_batch_info,
            )
            weighted_term_loss = term_loss * term_coef
            policy_loss += weighted_term_loss
            total_weighted_kl_loss = (
                weighted_term_loss if total_weighted_kl_loss is None else total_weighted_kl_loss + weighted_term_loss
            )
            component_name = _KL_REFERENCE_COMPONENT_NAMES[term_ref_key]
            metrics[f"kl_loss/{component_name}"] = Metric(value=term_loss, aggregation=metric_aggregation)
            metrics[f"kl_coef/{component_name}"] = term_coef
            metrics[f"kl_weighted_loss/{component_name}"] = Metric(
                value=weighted_term_loss,
                aggregation=metric_aggregation,
            )
            kl_components.append((term_loss, term_coef))

        if len(kl_components) == 1:
            term_loss, term_coef = kl_components[0]
            metrics["kl_loss"] = Metric(value=term_loss, aggregation=metric_aggregation)
            metrics["kl_coef"] = term_coef
        metrics["kl_weighted_loss"] = Metric(
            value=total_weighted_kl_loss,
            aggregation=metric_aggregation,
        )

    def aggregate_sampled_kl(kld: torch.Tensor) -> torch.Tensor:
        return agg_loss(
            loss_mat=kld,
            loss_mask=response_mask,
            loss_agg_mode="token-mean",
            **config.global_batch_info,
        )

    if "ref_log_prob" in data:
        policy_ref_kld = kl_penalty(logprob=log_prob, ref_logprob=data["ref_log_prob"], kl_penalty="kl")
        policy_ref_kl = aggregate_sampled_kl(policy_ref_kld)
        metrics["kl(policy||ref)"] = Metric(value=policy_ref_kl, aggregation=metric_aggregation)
        metrics["kl/current_policy_vs_frozen_ref"] = Metric(
            value=policy_ref_kl,
            aggregation=metric_aggregation,
        )
        if "base_log_prob" in data:
            base_ref_kld = kl_penalty(
                logprob=data["base_log_prob"],
                ref_logprob=data["ref_log_prob"],
                kl_penalty="kl",
            )
            metrics["kl/base_reference_vs_frozen_ref"] = Metric(
                value=aggregate_sampled_kl(base_ref_kld),
                aggregation=metric_aggregation,
            )
    if "base_log_prob" in data:
        base_kld = kl_penalty(logprob=log_prob, ref_logprob=data["base_log_prob"], kl_penalty="kl")
        policy_base_kl = aggregate_sampled_kl(base_kld)
        metrics["kl(base+lora||base)"] = Metric(value=policy_base_kl, aggregation=metric_aggregation)
        metrics["kl/current_policy_vs_base_reference"] = Metric(
            value=policy_base_kl,
            aggregation=metric_aggregation,
        )

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)

    # select fields and convert to padded tensor
    data = data.select("values", "returns", "response_mask").to_padded_tensor()
    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
    )

    metrics = {}

    metrics.update(
        {
            "critic/vf_loss": vf_loss.detach().item(),
            "critic/vf_clipfrac": vf_clipfrac.detach().item(),
            "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
        }
    )

    return vf_loss, metrics
