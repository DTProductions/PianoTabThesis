
# Requirements

Experiments were executed using **Python 3.12.7**.

# Setup

Here you can find the installation instructions for this repo.

1. Create a virtual environment with ```python -m venv .venv```

2. Enter the virtual environment.

3. Install Pytorch.

4. Execute ```pip install -r requirements.txt``` to install the remaining dependencies.

5. Execute ```pip install "autogluon[tabarena]==1.5.0"```

6. Execute ```pip install -e .``` from the project's root directory (FeatureExtractor)

7. gemma-2-2b-it requires users to accept specific conditions on HuggingFace. Log into HuggingFace and accept the conditions laid out in https://huggingface.co/google/gemma-2-2b-it.

8. Generate a HuggingFace access token.

9. Run ```python src/inference_pipeline/huggingface_setup.py``` and follow the instructions to setup HuggingFace locally.

# Experiments

To execute the pipeline experiments, run ```python src/inference_pipeline/run_experiments.py [initialize, resume, join] --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]```

# Evaluation

After executing the experiments, run ```python evaluation.py review --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]```.

After all data is properly reviewed, run ```python evaluation.py metrics --model [gemma2, qwen3, mistral] --split [0, 1, 2, 3, 4]``` to print out the metrics.
