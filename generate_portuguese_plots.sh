#!/bin/bash

# Generate actual vs predicted plots for gemma2
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model gemma2 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model gemma2 --fold 0 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model gemma2 --fold 1 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model gemma2 --fold 2 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model gemma2 --fold 3 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model gemma2 --fold 4 --lang pt

# Generate actual vs predicted plots for Qwen3
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model qwen3 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model qwen3 --fold 0 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model qwen3 --fold 1 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model qwen3 --fold 2 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model qwen3 --fold 3 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model qwen3 --fold 4 --lang pt

# Generate actual vs predicted plots for Mistral
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model mistral --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model mistral --fold 0 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model mistral --fold 1 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model mistral --fold 2 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model mistral --fold 3 --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model mistral --fold 4 --lang pt

# Generate actual vs predicted plots for AutoGluon (Non quantized, extreme)
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model autogluon --preset extreme --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model autogluon --fold 0 --preset extreme --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model autogluon --fold 1 --preset extreme --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model autogluon --fold 2 --preset extreme --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model autogluon --fold 3 --preset extreme --lang pt
python src/research/analysis/visualization/generate_actual_vs_predicted_plot.py --model autogluon --fold 4 --preset extreme --lang pt

# Generate split distribution graph
python src/research/analysis/visualization/generate_splits_distribution_graph.py --lang pt

# Generate note durations' histogram
python src/research/analysis/visualization/note_durations_histogram.py --lang pt

# Generate subtables distribution graph
python src/research/analysis/visualization/subtables_distribution_graph.py --lang pt

# Generate subtables similarity graph
python src/research/analysis/visualization/subtables_similarity_graph.py --lang pt