# PianoTabThesis

This repository contains the source code used in my bachelor's thesis at the Federal Institute of Espírito Santo (_Instituto Federal do Espírito Santo_), which investigates the capabilities of large language models (LLMs) in predicting the difficulty of piano pieces from tabular musical features.

The repository includes the complete experimental pipeline, covering MIDI feature extraction, dataset preparation, prompt construction, LLM inference, model benchmarking, performance evaluation, and result visualization.

## Repository Structure

The repository is organized into the following directories:

```text
PianoTabThesis/
├── dataset/                 # Datasets, MIDI files, extracted features, and research artifacts
├── graphics/                # Generated plots and visualizations
├── metrics/                 # Evaluation metrics and aggregated results
├── results/                 # Model predictions and experimental outputs
├── src/
│   ├── llm_engine/          # Reusable LLM inference and embedding infrastructure
│   │   ├── client/          # LLM client interfaces and implementations
│   │   └── embeddings/      # Text embedding interfaces and implementations
│   │
│   ├── piano_tab/           # PianoTab dataset handling and musical feature extraction
│   │   ├── dataset/         # PianoTab dataset implementation
│   │   └── extraction/      # Musical feature extraction methods
│   │
│   ├── research/            # Research-specific experimental workflows
│   │   ├── analysis/        # Experimental analysis and evaluation
│   │   │   ├── integration/ # Integration of experimental results
│   │   │   ├── statistics/  # Metric calculation and subtable evaluation
│   │   │   ├── utils/       # Analysis utilities
│   │   │   ├── verification/# Data and experimental verification
│   │   │   └── visualization/# Research plots and visualizations
│   │   │
│   │   ├── autogluon/       # AutoGluon regression benchmarks
│   │   ├── config/          # Project-wide research configuration
│   │   ├── feature_extraction/ # Dataset processing and feature extraction pipeline
│   │   └── inference_pipeline/  # LLM experiment orchestration and response processing
│   │
│   └── tabular_llm/         # Components for integrating tabular data with LLMs
│       ├── augmentation/    # Statistical table augmentation
│       ├── prompt_serialization/ # Table serialization and prompt construction
│       ├── sampling/        # Subtable sampling strategies
│       └── storage/         # Vector storage and retrieval
│
├── subtables/               # Subtables selected by the experimental pipeline
└── tests/                   # Integration and unit tests organized by package
```

Furthermore, the repository's root contains scripts for dependency installation, dataset preparation, feature extraction, model inference, benchmarking, metric calculation, and visualization.

## Experimental Pipeline

Due to the computational resources required to execute the complete experimental pipeline, the repository is designed to allow individual stages to be executed independently. This allows you to start at any stage of the experimental process without necessarily having to run all preceding stages.

All stages share a common setup, with additional requirements depending on the specific experiment being executed.

## Common Setup

Before running any experimental stage, follow the steps below to configure the project environment and install its shared dependencies. Moreover, all commands provided in this README should be executed from the repository's root directory.

> Although the project may work with other Python versions, all experiments were conducted using **Python 3.12.7**. To facilitate reproducibility, it is recommended to use the same version.

> This repository uses Bash scripts for several stages of the experimental pipeline. Therefore, all commands in this README are intended to be executed in a Bash terminal. On Windows, Git Bash or WSL can be used.

1. Create a virtual environment with ```python -m venv .venv```.

2. Enter the virtual environment.

3. Install Pytorch.

4. Run ```./install_dependencies.sh```.

## Stage 1: Data Extraction

This stage prepares the dataset and extracts the musical features used in the experiments.

1. Run ```./setup_data_extraction.sh``` to download the Piano Syllabus dataset and split it into chunks for multithreaded processing.

2. Run ```./extract_non_quantized_features.sh``` to extract the non-quantized feature set.

3. Rename, delete, or move ```./dataset/features.csv``` and ```./dataset/processed_features.csv```.

4. Run ```./extract_quantized_features.sh``` to extract the quantized feature set.

5. Run ```python src/research/feature_extraction/extract_notes.py``` to extract all notes from the Piano Syllabus dataset.



## Stage 2: Inference

This stage covers the execution of the LLM inference experiments and the AutoGluon benchmarks. Both can be executed independently, provided their respective feature sets are available (non-quantized for the LLMs and both non-quantized and quantized for AutoGluon).

If you want to skip Stage 1, you can download the prepared dataset containing the five quantized and non-quantized folds by executing ```python download_pianotab_dataset.py```.

> **download_pianotab_dataset.py** does not download the Piano Syllabus dataset's notes, only the quantized and non-quantized folds. This is not an issue, as Stage 2 does not require the notes.

## Stage 2.1: LLM Inference

This stage runs inference using the non-quantized feature set and three evaluated LLMs: Gemma2-2b-it, Qwen3-4B-Instruct-2507, and Mistral-7B-Instruct-v0.2.

### Hugging Face Setup

1. Gemma2-2b-it requires users to accept specific conditions on Hugging Face. Log into Hugging Face and accept the conditions laid out in https://huggingface.co/google/gemma-2-2b-it.

2. Generate a Hugging Face access token.

3. Run ```python ./src/research/inference_pipeline/huggingface_setup.py``` and follow the instructions to set up Hugging Face locally.

### Running Inference

The inference script ```run_llm_inference.sh``` requires two arguments: a model identifier and a fold index.

The available model identifiers are:

- gemma2
- qwen3
- mistral

The experiments use five folds, indexed from 0 to 4.

All combinations of models and folds must be executed, resulting in 15 inference runs (3 models * 5 folds). For example, to run Gemma 2 on fold 0: ```./run_llm_inference.sh gemma2 0```. Repeat the command for every model and fold combination.

Results are stored under ```results/[llm_id]/fold_[fold_id]/```, where **llm_id** and **fold_id** are the parameters passed to ```run_llm_inference.sh```.

### LLM Response Review

Before evaluating LLM predictions, their generated responses must be reviewed. This step allows invalid or incorrectly formatted responses to be manually inspected and corrected.

Run the following command for each model and fold: ```python ./src/research/inference_pipeline/review_responses.py --model gemma2 --fold 0```.

## Stage 2.2: AutoGluon Benchmark

This stage evaluates AutoGluon regression models using both quantized and non-quantized feature sets.

The benchmark supports five training presets:

- medium
- good
- high
- best
- extreme

The experiments use five folds, indexed from 0 to 4. All combinations of feature configurations, presets, and folds must be executed, resulting in 50 benchmark runs (2 feature configurations \* 5 presets \* 5 folds).

To execute the non-quantized benchmarks: ```./run_non_quantized_autogluon_benchmark.sh extreme```.

To execute the quantized benchmarks: ```./run_quantized_autogluon_benchmark.sh extreme```.

Replace **extreme** with the desired preset. Repeat the commands for all five presets to complete the experiments.

The non-quantized results are stored under ```./results/autogluon/```, while the quantized ones are stored in ```./results/autogluon_quantized/```, all organized by fold and preset.

## Stage 3: Evaluation

This stage processes the experimental outputs, calculates performance metrics, and generates visualizations and plots for the results.

If you want to skip both Stages 1 and 2, you'll need to download both the prepared dataset and the research artifacts by executing ```python download_pianotab_dataset.py``` and ```python download_research_artifacts.py```, respectively.

> **download_research_artifacts.py** downloads the pre-generated experimental results and supporting research artifacts, including LLM responses, AutoGluon predictions, notes, and subtables.

If you skipped Stage 1 and started from Stage 2, download **dataset.zip** from [Zenodo](https://zenodo.org/records/24360920) and extract it to the repository's root directory.

If you started from Stage 1 or Stage 2 rather than downloading the pre-generated research artifacts, you will also need to download **subtables.zip** from [Zenodo](https://zenodo.org/records/24360920) and extract it to the repository's root directory. You won`t need to do this if you already downloaded the research artifacts using ```download_research_artifacts.py```, as the subtables are already included.

## Stage 3.1: Metric Calculation

Once the LLM responses have been reviewed and the AutoGluon benchmarks have been completed, run: ```./calculate_metrics.sh```. This script calculates evaluation metrics for the LLMs, AutoGluon benchmarks, and trivial baselines, including both per-fold and cross-validation results. The generated reports are stored under ```./metrics/```, with separate directories for individual folds and cross-validation results.

## Stage 3.2: Visualization

Finally, generate the visualizations and plots using either English or Portuguese labels.

For English, run ```./generate_english_plots.sh```.

For Portuguese, run ```./generate_portuguese_plots.sh```.

The scripts generate visualizations and plots covering prediction performance, fold distributions, note durations, and subtable analysis. All generated graphics are stored under ```./graphics/```.

## Running Automated Tests

Before running the tests, make sure you have completed the **Common Setup** and downloaded the Piano Syllabus dataset by executing either ```python download_ps_dataset.py``` or ```./setup_data_extraction.sh```.

Some automated tests rely on MIDI files from the original Piano Syllabus dataset. The ```download_ps_dataset.py``` script retrieves these files and copies the required test fixtures into the tests directory. Since ```setup_data_extraction.sh``` already executes ```download_ps_dataset.py```, there is no need to run both commands. 

The test suite can be executed using **pytest**, specifying the desired test files or directories under ```./tests/``` to control which tests are executed.