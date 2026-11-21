#!/bin/bash
export PYTHONUNBUFFERED=1

echo "preset: $1"

python src/research/autogluon/autogluon_benchmark.py --preset "$1" --fold 0
python src/research/autogluon/autogluon_benchmark.py --preset "$1" --fold 1
python src/research/autogluon/autogluon_benchmark.py --preset "$1" --fold 2
python src/research/autogluon/autogluon_benchmark.py --preset "$1" --fold 3
python src/research/autogluon/autogluon_benchmark.py --preset "$1" --fold 4