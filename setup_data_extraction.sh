#!/bin/bash
export PYTHONUNBUFFERED=1

python download_ps_dataset.py
python src/research/feature_extraction/chunking.py