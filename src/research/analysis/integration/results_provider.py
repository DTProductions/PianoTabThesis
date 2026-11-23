import pandas as pd
from research.inference_pipeline.serialization import ResponseInformation, PromptInformation
from piano_tab.dataset.PianoTabDataset import PianoTabDataset
from research.autogluon.constants import AUTOGLUON_RESULTS_DIR, AUTOGLUON_QUANTIZED_RESULTS_DIR
from research.config.project_constants import PROJECT_ROOT
from research.feature_extraction.constants import NOTE_OCCURRENCES_CSV_PATH
from research.analysis.statistics.subtable_evaluation import MarkdownTable
import polars as pl
from research.analysis.utils.markdown_utils import load_difficulties
from research.analysis.constants import LLMId, AutogluonPresets

RESULTS_DIR = PROJECT_ROOT / "results"

class ResultsProvider:
    def __init__(self):
        self.dataset = PianoTabDataset(PROJECT_ROOT / "dataset")

    def get_llm_predictions(self, llm: LLMId, fold: int) -> list[tuple[float | None, float]]:
        '''Grabs all LLM predictions and the matching expected values.
        
        Args:
            llm: The LLM's identifier.
            fold: The fold where the predictions will be extracted from.

        Returns:
            A list of tuples in the format (predicted, expected)
        '''
        # Only non-quantized data was used by the LLMs
        test_df = self.dataset.get_test_split(fold=fold, quantized=False)

        reviewed_responses = RESULTS_DIR / llm / f"fold_{fold}" / "reviewed_responses.jsonl"

        responses = ResponseInformation.load_all(reviewed_responses)
        print(f"{len(responses)} responses loaded")

        predictions = []
        for response in responses:
            # The ID corresponds to the positional index in the original test DataFrame.
            # Therefore, test_df must be loaded from the same dataset split used during prompt generation.
            single_record_df = test_df.iloc[[response.prompt_information.id]]
            expected_difficulty = single_record_df["difficulty"].iloc[0]

            predictions.append((response.predicted_number, expected_difficulty))

        return predictions

    def get_autogluon_predictions(self, fold: int, preset: AutogluonPresets, quantized: bool = False) -> list[tuple[float, float]]:
        '''Retrieves AutoGluon predictions and their corresponding expected values.

        Args:
            fold: Dataset fold to retrieve predictions from.
            preset: AutoGluon training preset used for the experiment.
            quantized: Whether to use the quantized feature dataset.

        Returns:
            A list of (predicted, expected) value pairs.
        '''
        if fold >= self.dataset.folds or fold < 0:
            raise ValueError(f"fold must be in the interval [0,{self.dataset.folds - 1}], got {fold}")

        if quantized:
            quantized_results = AUTOGLUON_QUANTIZED_RESULTS_DIR / f"fold_{fold}" / f"{preset}" / "predictions.csv"
            predictions_df = pd.read_csv(quantized_results)            
        else:
            non_quantized_results = AUTOGLUON_RESULTS_DIR / f"fold_{fold}" / f"{preset}" / "predictions.csv"
            predictions_df = pd.read_csv(non_quantized_results)

        predictions = list(zip(predictions_df["predicted"].tolist(), predictions_df["expected"].tolist()))
        return predictions

    def get_mean_baseline_predictions(self, fold: int) -> list[tuple[float, float]]:
        '''Generates mean baseline predictions and their corresponding expected values.

        The baseline predicts the mean difficulty of the training split for every
        sample in the test split.

        Args:
            fold: Dataset fold used to retrieve the training and test splits.

        Returns:
            A list of (predicted, expected) difficulty pairs.
        '''
        test_df = self.dataset.get_test_split(fold=fold, quantized=False)
        train_df = self.dataset.get_train_split(fold=fold, quantized=False)

        mean_difficulty = train_df["difficulty"].mean()

        predictions = [(mean_difficulty, expected) for expected in test_df["difficulty"]]
        return predictions

    def get_mode_baseline_predictions(self, fold: int) -> list[tuple[float, float]]:
        '''Generates mode baseline predictions and their corresponding expected values.

        The baseline predicts the most frequent difficulty level in the training
        split for every sample in the test split.

        Args:
            fold: Dataset fold used to retrieve the training and test splits.

        Returns:
            A list of (predicted, expected) difficulty pairs.
        '''
        test_df = self.dataset.get_test_split(fold=fold, quantized=False)
        train_df = self.dataset.get_train_split(fold=fold, quantized=False)

        most_frequent_level = train_df["difficulty"].mode()[0]

        predictions = [(most_frequent_level, expected) for expected in test_df["difficulty"]]
        return predictions

    def get_note_occurrences(self) -> pl.DataFrame:
        '''Retrieves the calculated note occurrences on the PianoSyllabusDataset.

        Returns:
            A dataframe containing the note occurrences
        '''
        return pl.read_csv(NOTE_OCCURRENCES_CSV_PATH, encoding="utf8")

    def get_prompts_subtable_difficulties(self, llm: LLMId, fold: int) -> list[int]:
        '''Loads all prompts for a given LLM and fold and extracts the difficulty
        values from their sampled subtables.

        Args:
            llm: The LLM whose prompts will be loaded.
            fold: The fold index used to locate the corresponding prompts.

        Returns:
            A list containing the difficulty values found across all sampled
            subtables.
        '''
        if fold >= self.dataset.folds or fold < 0:
            raise ValueError(f"fold must be in the interval [0,{self.dataset.folds - 1}], got {fold}")

        prompts = PromptInformation.load_all(RESULTS_DIR / llm / f"fold_{fold}" / "prompts.jsonl")

        all_difficulties = []
        for prompt in prompts:
            all_difficulties.extend(load_difficulties(prompt.generated_prompt.sampled_table))

        return all_difficulties

    def get_prompts_subtables(self, llm: LLMId, fold: int) -> list[MarkdownTable]:
        if fold >= self.dataset.folds or fold < 0:
            raise ValueError(f"fold must be in the interval [0,{self.dataset.folds - 1}], got {fold}")

        prompts = PromptInformation.load_all(RESULTS_DIR / llm / f"fold_{fold}" / "prompts.jsonl")
        tables = [MarkdownTable(prompt.generated_prompt.sampled_table) for prompt in prompts]
        return tables
