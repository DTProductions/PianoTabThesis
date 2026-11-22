#!/bin/bash

# Calculate cross validation metrics (AutoGluon Non Quantized)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium > ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt

# Calculate per fold validation metrics (AutoGluon Non Quantized Extreme)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 0 > ./metrics/fold/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 1 >> ./metrics/fold/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 2 >> ./metrics/fold/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 3 >> ./metrics/fold/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 4 >> ./metrics/fold/autogluon_non_quantized_extreme.txt

# Calculate cross validation metrics (AutoGluon Quantized)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium > ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt

# Calculate LLMs' cross validation metrics
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 > ./metrics/cross_validation/llm_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 >> ./metrics/cross_validation/llm_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral >> ./metrics/cross_validation/llm_cross_val_metrics.txt

# Calculate per fold valitation metrics for gemma2
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 0 > ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 1 >> ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 2 >> ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 3 >> ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 4 >> ./metrics/fold/gemma2.txt

# Calculate per fold valitation metrics for Qwen3
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 0 > ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 1 >> ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 2 >> ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 3 >> ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 4 >> ./metrics/fold/qwen3.txt

# Calculate per fold valitation metrics for Mistral
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 0 > ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 1 >> ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 2 >> ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 3 >> ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 4 >> ./metrics/fold/mistral.txt