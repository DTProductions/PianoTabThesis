import math
import numpy as np
from dataclasses import dataclass
from evaluation.evaluators import MetricsEvaluator

@dataclass
class SplitMetrics:
    mse: float
    rmse: float
    mae: float
    acc1: float
    spearmanr: float
    unique: float
    invalid: float

    @classmethod
    def from_evaluator(cls, evaluator: MetricsEvaluator) -> "SplitMetrics":
        mse = evaluator.mse()
        rmse = math.sqrt(mse)
        mae = evaluator.mae()
        acc1 = evaluator.accuracy_within_1()
        spearmanr = evaluator.spearmanr()
        unique = len(evaluator.unique_predictions())
        invalid = evaluator.invalid_responses()

        return cls(
            mse=mse,
            rmse=rmse,
            mae=mae,
            acc1=acc1,
            spearmanr=spearmanr,
            unique=unique,
            invalid=invalid
        )

@dataclass
class CrossMetric:
    mean: float
    deviation: float

@dataclass
class CrossValidationMetrics:
    mse: CrossMetric
    rmse: CrossMetric
    mae: CrossMetric
    acc1: CrossMetric
    spearmanr: CrossMetric
    unique: CrossMetric
    invalid: CrossMetric

    @classmethod
    def from_splits(cls, splits: list[SplitMetrics]) -> "CrossValidationMetrics":
        mse_list = [split.mse for split in splits]
        rmse_list = [split.rmse for split in splits]
        mae_list = [split.mae for split in splits]
        acc1_list = [split.acc1 for split in splits]
        spearmanr_list = [split.spearmanr for split in splits]
        unique_list = [split.unique for split in splits]
        invalid_list = [split.invalid for split in splits]

        mse_mean = sum(mse_list) / len(mse_list)
        rmse_mean = sum(rmse_list) / len(rmse_list)
        mae_mean = sum(mae_list) / len(mae_list)
        acc1_mean = sum(acc1_list) / len(acc1_list)
        spearmanr_mean = sum(spearmanr_list) / len(spearmanr_list)
        unique_mean = sum(unique_list) / len(unique_list)
        invalid_mean = sum(invalid_list) / len(invalid_list)

        mse_deviation = np.std(mse_list)
        rmse_deviation = np.std(rmse_list)
        mae_deviation = np.std(mae_list)
        acc1_deviation = np.std(acc1_list)
        spearmanr_deviation = np.std(spearmanr_list)
        unique_deviation = np.std(unique_list)
        invalid_deviation = np.std(invalid_list)

        mse = CrossMetric(mean=mse_mean, deviation=mse_deviation)
        rmse = CrossMetric(mean=rmse_mean, deviation=rmse_deviation)
        mae = CrossMetric(mean=mae_mean, deviation=mae_deviation)
        acc1 = CrossMetric(mean=acc1_mean, deviation=acc1_deviation)
        spearmanr = CrossMetric(mean=spearmanr_mean, deviation=spearmanr_deviation)
        unique = CrossMetric(mean=unique_mean, deviation=unique_deviation)
        invalid = CrossMetric(mean=invalid_mean, deviation=invalid_deviation)

        return cls(
            mse=mse,
            rmse=rmse,
            mae=mae,
            acc1=acc1,
            spearmanr=spearmanr,
            unique=unique,
            invalid=invalid
        )