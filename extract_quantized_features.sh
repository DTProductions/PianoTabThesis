#!/bin/bash
export PYTHONUNBUFFERED=1

if [ -f "dataset/processed_features.csv" ]; then
    echo "processed_features.csv already exists. Aborting."
    exit 1
fi

if [ -f "dataset/features.csv" ]; then
    echo "features.csv already exists. Aborting."
    exit 1
fi

# Raw data extraction
python src/research/feature_extraction/dataset_extractor.py extract -q
python src/research/feature_extraction/dataset_extractor.py merge

# Post-processing
python src/research/feature_extraction/dataset_extractor.py process

# Generate splits
python src/research/feature_extraction/split.py --fold 0 --quantized
python src/research/feature_extraction/split.py --fold 1 --quantized
python src/research/feature_extraction/split.py --fold 2 --quantized
python src/research/feature_extraction/split.py --fold 3 --quantized
python src/research/feature_extraction/split.py --fold 4 --quantized

# Update headers
python src/research/feature_extraction/split.py --fold 0 --quantized --updateheaders
python src/research/feature_extraction/split.py --fold 1 --quantized --updateheaders
python src/research/feature_extraction/split.py --fold 2 --quantized --updateheaders
python src/research/feature_extraction/split.py --fold 3 --quantized --updateheaders
python src/research/feature_extraction/split.py --fold 4 --quantized --updateheaders