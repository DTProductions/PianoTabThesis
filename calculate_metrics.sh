#!/bin/bash

# Calculate cross validation metrics (AutoGluon Non Quantized)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium > ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme >> ./metrics/cross_validation/autogluon_non_quantized_cross_val_metrics.txt

# Calculate per fold validation metrics (AutoGluon Non Quantized Extreme)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 0 > ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 1 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 2 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 3 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset extreme --fold 4 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_extreme.txt

# Calculate per fold validation metrics (AutoGluon Non Quantized Best)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best --fold 0 > ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best --fold 1 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best --fold 2 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best --fold 3 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset best --fold 4 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_best.txt

# Calculate per fold validation metrics (AutoGluon Non Quantized High)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high --fold 0 > ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high --fold 1 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high --fold 2 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high --fold 3 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset high --fold 4 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_high.txt

# Calculate per fold validation metrics (AutoGluon Non Quantized Good)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good --fold 0 > ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good --fold 1 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good --fold 2 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good --fold 3 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset good --fold 4 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_good.txt

# Calculate per fold validation metrics (AutoGluon Non Quantized Medium)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium --fold 0 > ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium --fold 1 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium --fold 2 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium --fold 3 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon --preset medium --fold 4 >> ./metrics/fold/autogluon_non_quantized/autogluon_non_quantized_medium.txt



# Calculate cross validation metrics (AutoGluon Quantized)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium > ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme >> ./metrics/cross_validation/autogluon_quantized_cross_val_metrics.txt

# Calculate per fold validation metrics (AutoGluon Quantized Extreme)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme --fold 0 > ./metrics/fold/autogluon_quantized/autogluon_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme --fold 1 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme --fold 2 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme --fold 3 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_extreme.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset extreme --fold 4 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_extreme.txt

# Calculate per fold validation metrics (AutoGluon Quantized Best)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best --fold 0 > ./metrics/fold/autogluon_quantized/autogluon_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best --fold 1 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best --fold 2 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best --fold 3 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_best.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset best --fold 4 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_best.txt

# Calculate per fold validation metrics (AutoGluon Quantized High)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high --fold 0 > ./metrics/fold/autogluon_quantized/autogluon_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high --fold 1 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high --fold 2 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high --fold 3 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_high.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset high --fold 4 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_high.txt

# Calculate per fold validation metrics (AutoGluon Quantized Good)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good --fold 0 > ./metrics/fold/autogluon_quantized/autogluon_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good --fold 1 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good --fold 2 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good --fold 3 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_good.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset good --fold 4 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_good.txt

# Calculate per fold validation metrics (AutoGluon Quantized Medium)
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium --fold 0 > ./metrics/fold/autogluon_quantized/autogluon_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium --fold 1 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium --fold 2 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium --fold 3 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_medium.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor autogluon_quantized --preset medium --fold 4 >> ./metrics/fold/autogluon_quantized/autogluon_quantized_medium.txt



# Calculate LLMs' cross validation metrics
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 > ./metrics/cross_validation/llm_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 >> ./metrics/cross_validation/llm_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral >> ./metrics/cross_validation/llm_cross_val_metrics.txt

# Calculate pessimistic cross validation metrics.
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --pessimistic > ./metrics/cross_validation/pessimistic_llm_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --pessimistic >> ./metrics/cross_validation/pessimistic_llm_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --pessimistic >> ./metrics/cross_validation/pessimistic_llm_cross_val_metrics.txt

# Calculate per fold validation metrics for gemma2
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 0 > ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 1 >> ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 2 >> ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 3 >> ./metrics/fold/gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 4 >> ./metrics/fold/gemma2.txt

# Calculate per fold validation metrics for Qwen3
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 0 > ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 1 >> ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 2 >> ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 3 >> ./metrics/fold/qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 4 >> ./metrics/fold/qwen3.txt

# Calculate per fold validation metrics for Mistral
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 0 > ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 1 >> ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 2 >> ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 3 >> ./metrics/fold/mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 4 >> ./metrics/fold/mistral.txt

# Calculate pessimistic per fold validation metrics for Gemma2
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 0 --pessimistic > ./metrics/fold/pessimistic_gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 1 --pessimistic >> ./metrics/fold/pessimistic_gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 2 --pessimistic >> ./metrics/fold/pessimistic_gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 3 --pessimistic >> ./metrics/fold/pessimistic_gemma2.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor gemma2 --fold 4 --pessimistic >> ./metrics/fold/pessimistic_gemma2.txt

# Calculate pessimistic per fold validation metrics for Qwen3
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 0 --pessimistic > ./metrics/fold/pessimistic_qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 1 --pessimistic >> ./metrics/fold/pessimistic_qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 2 --pessimistic >> ./metrics/fold/pessimistic_qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 3 --pessimistic >> ./metrics/fold/pessimistic_qwen3.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor qwen3 --fold 4 --pessimistic >> ./metrics/fold/pessimistic_qwen3.txt

# Calculate pessimistic per fold validation metrics for Mistral
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 0 --pessimistic > ./metrics/fold/pessimistic_mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 1 --pessimistic >> ./metrics/fold/pessimistic_mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 2 --pessimistic >> ./metrics/fold/pessimistic_mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 3 --pessimistic >> ./metrics/fold/pessimistic_mistral.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mistral --fold 4 --pessimistic >> ./metrics/fold/pessimistic_mistral.txt

# Calculate baseline's cross validation metrics
python src/research/analysis/statistics/calculate_metrics.py --predictor mode_predictor > ./metrics/cross_validation/baseline_cross_val_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mean_predictor >> ./metrics/cross_validation/baseline_cross_val_metrics.txt

# Calculate per fold baseline validation metrics (mode)
python src/research/analysis/statistics/calculate_metrics.py --predictor mode_predictor --fold 0 > ./metrics/fold/mode_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mode_predictor --fold 1 >> ./metrics/fold/mode_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mode_predictor --fold 2 >> ./metrics/fold/mode_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mode_predictor --fold 3 >> ./metrics/fold/mode_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mode_predictor --fold 4 >> ./metrics/fold/mode_baseline_metrics.txt

# Calculate per fold baseline validation metrics (mean)
python src/research/analysis/statistics/calculate_metrics.py --predictor mean_predictor --fold 0 > ./metrics/fold/mean_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mean_predictor --fold 1 >> ./metrics/fold/mean_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mean_predictor --fold 2 >> ./metrics/fold/mean_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mean_predictor --fold 3 >> ./metrics/fold/mean_baseline_metrics.txt
python src/research/analysis/statistics/calculate_metrics.py --predictor mean_predictor --fold 4 >> ./metrics/fold/mean_baseline_metrics.txt