#!/bin/bash
export PYTHONUNBUFFERED=1

echo "LLM: $1"
echo "Fold: $2"

python src/research/inference_pipeline/run_experiments.py initialize --model "$1" --fold "$2"
python src/research/inference_pipeline/run_experiments.py resume --model "$1" --fold "$2"
python src/research/inference_pipeline/run_experiments.py join --model "$1" --fold "$2"