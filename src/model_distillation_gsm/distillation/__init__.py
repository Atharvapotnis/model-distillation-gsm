"""Wasserstein parameter-distribution distillation."""

from .config import DistillationConfig
from .evaluator import BatchedVEVPEvaluator, REDUCED_PARAMETER_FIELDS, ReducedVEVPEvaluator
from .training import train_distillation

__all__ = ["BatchedVEVPEvaluator", "DistillationConfig", "REDUCED_PARAMETER_FIELDS", "ReducedVEVPEvaluator", "train_distillation"]
