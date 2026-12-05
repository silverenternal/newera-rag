"""Mature framework adapters used inside governed training deliveries."""

from .hf_causal_lm import (
    HFCausalBatchResult,
    HFCheckpointPayload,
    UncertainOptimizerUpdateError,
    forward_hf_causal_lm_batch,
    shifted_causal_nll,
    train_governed_hf_causal_lm_batch,
)
from .checkpoint_bundle import (
    encode_hf_checkpoint_bundle,
    extract_hf_model_directory,
    inspect_hf_checkpoint_bundle,
    materialized_hf_model_directory,
    restore_hf_checkpoint_bundle,
)

__all__ = [
    "HFCausalBatchResult", "HFCheckpointPayload", "UncertainOptimizerUpdateError",
    "encode_hf_checkpoint_bundle", "extract_hf_model_directory", "inspect_hf_checkpoint_bundle",
    "materialized_hf_model_directory", "restore_hf_checkpoint_bundle",
    "forward_hf_causal_lm_batch", "shifted_causal_nll", "train_governed_hf_causal_lm_batch",
]
