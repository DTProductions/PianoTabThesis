from research.inference_pipeline.orchestrator import Pipeline
from research.inference_pipeline.serialization import PromptInformation, InferenceCheckpoint, UniquePrefixes, ResponseInformation
from pathlib import Path
import pandas as pd
import pytest

class TestPipeline:
    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_checkpoint_initialization(self, model: str, tmp_path: Path):
        train_columns = [
            "pitch_range",
            "bpm",
            "average_pitch",
            "duration",
            "deviation",
            "note_count",
            "tempo_variation",
            "pitch_entropy",
            "rhythm_complexity",
            "key_signature",
            "shortest_note",
            "average_duration",
            "pitch_deviation",
            "velocity",
            "difficulty"
        ]

        train_df = pd.DataFrame([
            [12, 120.5, 64.2, 3.5, 4, 1.24, 85, 5.2, 0.71, 2.3, 2, 0.25, 0.41, 4.8, 78],
            [18, 132.0, 67.8, 4.2, 6, 1.87, 102, 7.1, 0.83, 3.1, 4, 0.125, 0.38, 5.6, 82],
            [9, 98.3, 59.4, 2.8, 3, 0.92, 64, 3.4, 0.62, 1.8, 0, 0.5, 0.44, 3.2, 71],
            [24, 145.7, 71.3, 5.1, 8, 2.43, 137, 9.8, 0.91, 4.2, 6, 0.125, 0.35, 7.1, 88],
            [15, 110.2, 62.7, 3.1, 5, 1.31, 91, 4.7, 0.76, 2.6, 3, 0.25, 0.39, 4.4, 75],
            [21, 126.8, 69.1, 4.7, 7, 2.05, 119, 6.5, 0.85, 3.7, 5, 0.125, 0.37, 6.2, 84],
            [7, 87.5, 55.8, 2.3, 2, 0.76, 52, 2.9, 0.54, 1.4, -2, 0.5, 0.47, 2.7, 68],
            [27, 151.4, 73.6, 5.8, 9, 2.91, 148, 11.2, 0.94, 4.8, 7, 0.0625, 0.33, 8.3, 92],
            [11, 105.6, 61.9, 2.9, 4, 1.08, 73, 3.8, 0.68, 2.1, 1, 0.25, 0.42, 3.9, 73],
            [19, 138.9, 68.4, 4.4, 7, 1.96, 111, 7.8, 0.87, 3.5, 5, 0.125, 0.36, 6.5, 86],
            [14, 116.7, 63.5, 3.6, 5, 1.42, 94, 5.1, 0.73, 2.8, 2, 0.25, 0.40, 4.7, 77],
            [23, 143.2, 70.7, 5.3, 8, 2.57, 131, 9.1, 0.92, 4.4, 4, 0.125, 0.34, 7.6, 89],
            [8, 92.4, 57.3, 2.5, 2, 0.81, 58, 3.1, 0.59, 1.6, -1, 0.5, 0.46, 2.9, 69],
            [17, 129.5, 66.6, 4.0, 6, 1.73, 106, 6.9, 0.81, 3.3, 3, 0.25, 0.37, 5.8, 81],
            [25, 147.8, 72.1, 5.6, 9, 2.74, 142, 10.4, 0.93, 4.6, 6, 0.0625, 0.32, 8.0, 91],
        ], columns=train_columns)

        test_columns = [
            "pitch_range",
            "bpm",
            "average_pitch",
            "duration",
            "deviation",
            "note_count",
            "tempo_variation",
            "pitch_entropy",
            "rhythm_complexity",
            "key_signature",
            "shortest_note",
            "average_duration",
            "pitch_deviation",
            "velocity",
        ]
        test_df = pd.DataFrame([
            [10, 101.4, 60.8, 2.7, 3, 1.02, 69, 3.6, 0.65, 1.9, 1, 0.5, 0.43, 3.5],
            [20, 134.6, 68.9, 4.5, 7, 2.11, 115, 7.4, 0.86, 3.6, 5, 0.125, 0.36, 6.7],
            [13, 112.8, 63.1, 3.3, 5, 1.37, 88, 4.9, 0.74, 2.5, 2, 0.25, 0.40, 4.5],
            [26, 149.3, 74.2, 5.9, 9, 2.88, 153, 10.7, 0.95, 4.9, 7, 0.0625, 0.31, 8.5],
            [6, 83.7, 54.6, 2.1, 1, 0.63, 47, 2.4, 0.51, 1.2, -3, 0.5, 0.49, 2.2],
        ], columns=test_columns)

        prompts_output = tmp_path / "prompts.jsonl"
        assert not prompts_output.exists()

        responses_path = tmp_path / "responses"
        responses_path.mkdir()
        assert not any(path.is_file() for path in responses_path.iterdir())

        prefixes_output = tmp_path / "prefixes.json"
        assert not prefixes_output.exists()

        checkpoint_output = tmp_path / "checkpoint.json"
        assert not checkpoint_output.exists()

        pipeline = Pipeline(model=model)
        pipeline.initialize_checkpoint(
            train=train_df,
            test=test_df,
            prompts_output=str(prompts_output),
            responses_path=str(responses_path),
            prefixes_output=str(prefixes_output),
            checkpoint_output=str(checkpoint_output)
        )

        assert prompts_output.exists()
        assert prefixes_output.exists()
        assert checkpoint_output.exists()
        assert not any(path.is_file() for path in responses_path.iterdir())

        loaded_prompts = PromptInformation.load_all(str(prompts_output))
        assert len(loaded_prompts) == 5

        for prompt in loaded_prompts:
            assert prompt.llm_id == pipeline.model_id
            assert prompt.id >= 0
            assert prompt.augmentation_token_count > 0
            assert prompt.prompt_token_count > 0
            assert prompt.query_token_count > 0
            assert prompt.table_token_count > 0
            assert len(prompt.generated_prompt.query.strip()) > 0
            assert len(prompt.generated_prompt.augmentation.strip()) > 0
            assert len(prompt.generated_prompt.prompt.strip()) > 0
            assert len(prompt.generated_prompt.sampled_table.strip()) > 0

        assert len({prompt.id for prompt in loaded_prompts}) == len(loaded_prompts)
        assert {prompt.id for prompt in loaded_prompts} == {0, 1, 2, 3, 4}

        loaded_prefixes = UniquePrefixes.load(str(prefixes_output))
        assert len(loaded_prefixes.prefixes) > 0

        loaded_checkpoint = InferenceCheckpoint.load(str(checkpoint_output))
        assert loaded_checkpoint.model_id == pipeline.model_id
        assert len(loaded_checkpoint.completed_ids) == 0
        assert loaded_checkpoint.prompts == loaded_prompts
        assert loaded_checkpoint.unique_prefixes == loaded_prefixes
        assert loaded_checkpoint._prefixes_file == str(prefixes_output)
        assert loaded_checkpoint._prompts_file == str(prompts_output)
        assert loaded_checkpoint._responses_path == str(responses_path)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_resume_checkpoint_single_time(self, model: str, tmp_path: Path):
        train_columns = [
            "pitch_range",
            "bpm",
            "average_pitch",
            "duration",
            "deviation",
            "note_count",
            "tempo_variation",
            "pitch_entropy",
            "rhythm_complexity",
            "key_signature",
            "shortest_note",
            "average_duration",
            "pitch_deviation",
            "velocity",
            "difficulty"
        ]

        train_df = pd.DataFrame([
            [12, 120.5, 64.2, 3.5, 4, 1.24, 85, 5.2, 0.71, 2.3, 2, 0.25, 0.41, 4.8, 78],
            [18, 132.0, 67.8, 4.2, 6, 1.87, 102, 7.1, 0.83, 3.1, 4, 0.125, 0.38, 5.6, 82],
            [9, 98.3, 59.4, 2.8, 3, 0.92, 64, 3.4, 0.62, 1.8, 0, 0.5, 0.44, 3.2, 71],
            [24, 145.7, 71.3, 5.1, 8, 2.43, 137, 9.8, 0.91, 4.2, 6, 0.125, 0.35, 7.1, 88],
            [15, 110.2, 62.7, 3.1, 5, 1.31, 91, 4.7, 0.76, 2.6, 3, 0.25, 0.39, 4.4, 75],
            [21, 126.8, 69.1, 4.7, 7, 2.05, 119, 6.5, 0.85, 3.7, 5, 0.125, 0.37, 6.2, 84],
            [7, 87.5, 55.8, 2.3, 2, 0.76, 52, 2.9, 0.54, 1.4, -2, 0.5, 0.47, 2.7, 68],
            [27, 151.4, 73.6, 5.8, 9, 2.91, 148, 11.2, 0.94, 4.8, 7, 0.0625, 0.33, 8.3, 92],
            [11, 105.6, 61.9, 2.9, 4, 1.08, 73, 3.8, 0.68, 2.1, 1, 0.25, 0.42, 3.9, 73],
            [19, 138.9, 68.4, 4.4, 7, 1.96, 111, 7.8, 0.87, 3.5, 5, 0.125, 0.36, 6.5, 86],
            [14, 116.7, 63.5, 3.6, 5, 1.42, 94, 5.1, 0.73, 2.8, 2, 0.25, 0.40, 4.7, 77],
            [23, 143.2, 70.7, 5.3, 8, 2.57, 131, 9.1, 0.92, 4.4, 4, 0.125, 0.34, 7.6, 89],
            [8, 92.4, 57.3, 2.5, 2, 0.81, 58, 3.1, 0.59, 1.6, -1, 0.5, 0.46, 2.9, 69],
            [17, 129.5, 66.6, 4.0, 6, 1.73, 106, 6.9, 0.81, 3.3, 3, 0.25, 0.37, 5.8, 81],
            [25, 147.8, 72.1, 5.6, 9, 2.74, 142, 10.4, 0.93, 4.6, 6, 0.0625, 0.32, 8.0, 91],
        ], columns=train_columns)

        test_columns = [
            "pitch_range",
            "bpm",
            "average_pitch",
            "duration",
            "deviation",
            "note_count",
            "tempo_variation",
            "pitch_entropy",
            "rhythm_complexity",
            "key_signature",
            "shortest_note",
            "average_duration",
            "pitch_deviation",
            "velocity",
        ]
        test_df = pd.DataFrame([
            [10, 101.4, 60.8, 2.7, 3, 1.02, 69, 3.6, 0.65, 1.9, 1, 0.5, 0.43, 3.5],
            [20, 134.6, 68.9, 4.5, 7, 2.11, 115, 7.4, 0.86, 3.6, 5, 0.125, 0.36, 6.7],
            [13, 112.8, 63.1, 3.3, 5, 1.37, 88, 4.9, 0.74, 2.5, 2, 0.25, 0.40, 4.5],
            [26, 149.3, 74.2, 5.9, 9, 2.88, 153, 10.7, 0.95, 4.9, 7, 0.0625, 0.31, 8.5],
            [6, 83.7, 54.6, 2.1, 1, 0.63, 47, 2.4, 0.51, 1.2, -3, 0.5, 0.49, 2.2],
        ], columns=test_columns)

        prompts_output = tmp_path / "prompts.jsonl"
        assert not prompts_output.exists()

        responses_path = tmp_path / "responses"
        responses_path.mkdir()
        assert not any(path.is_file() for path in responses_path.iterdir())

        prefixes_output = tmp_path / "prefixes.json"
        assert not prefixes_output.exists()

        checkpoint_output = tmp_path / "checkpoint.json"
        assert not checkpoint_output.exists()

        pipeline = Pipeline(model=model)
        pipeline.initialize_checkpoint(
            train=train_df,
            test=test_df,
            prompts_output=str(prompts_output),
            responses_path=str(responses_path),
            prefixes_output=str(prefixes_output),
            checkpoint_output=str(checkpoint_output)
        )

        unique_prefixes_before_resume = UniquePrefixes.load(str(prefixes_output))
        prompts_before_resume = PromptInformation.load_all(str(prompts_output))

        assert not any(path.is_file() for path in responses_path.iterdir())

        pipeline.resume_checkpoint(str(checkpoint_output))

        unique_prefixes_after_resume = UniquePrefixes.load(str(prefixes_output))
        prompts_after_resume = PromptInformation.load_all(str(prompts_output))

        assert unique_prefixes_after_resume == unique_prefixes_before_resume
        assert prompts_after_resume == prompts_before_resume

        for i in range(5):
            assert (responses_path / f"{i}.jsonl").exists()

        joined_responses_path = tmp_path / "joined_responses.jsonl"
        ResponseInformation.join_files(str(responses_path), str(joined_responses_path))

        loaded_responses = ResponseInformation.load_all(joined_responses_path)
        assert len(loaded_responses) == 5

        verified_prompts = []
        for loaded_response in loaded_responses:
            assert loaded_response.llm_id == pipeline.model_id
            assert len(loaded_response.response.strip()) > 0
            assert loaded_response.response_token_count > 0

            # Since each row in the seed data is different, all prompts should also be different
            assert loaded_response.prompt_information not in verified_prompts
            verified_prompts.append(loaded_response.prompt_information)

            try:
                prediction = float(loaded_response.response)
                assert loaded_response.predicted_number == pytest.approx(prediction)
            except ValueError:
                assert loaded_response.predicted_number == None

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_resume_checkpoint_multiple_times(self, model: str, tmp_path):
        train_columns = [
            "pitch_range",
            "bpm",
            "average_pitch",
            "duration",
            "deviation",
            "note_count",
            "tempo_variation",
            "pitch_entropy",
            "rhythm_complexity",
            "key_signature",
            "shortest_note",
            "average_duration",
            "pitch_deviation",
            "velocity",
            "difficulty"
        ]

        train_df = pd.DataFrame([
            [12, 120.5, 64.2, 3.5, 4, 1.24, 85, 5.2, 0.71, 2.3, 2, 0.25, 0.41, 4.8, 78],
            [18, 132.0, 67.8, 4.2, 6, 1.87, 102, 7.1, 0.83, 3.1, 4, 0.125, 0.38, 5.6, 82],
            [9, 98.3, 59.4, 2.8, 3, 0.92, 64, 3.4, 0.62, 1.8, 0, 0.5, 0.44, 3.2, 71],
            [24, 145.7, 71.3, 5.1, 8, 2.43, 137, 9.8, 0.91, 4.2, 6, 0.125, 0.35, 7.1, 88],
            [15, 110.2, 62.7, 3.1, 5, 1.31, 91, 4.7, 0.76, 2.6, 3, 0.25, 0.39, 4.4, 75],
            [21, 126.8, 69.1, 4.7, 7, 2.05, 119, 6.5, 0.85, 3.7, 5, 0.125, 0.37, 6.2, 84],
            [7, 87.5, 55.8, 2.3, 2, 0.76, 52, 2.9, 0.54, 1.4, -2, 0.5, 0.47, 2.7, 68],
            [27, 151.4, 73.6, 5.8, 9, 2.91, 148, 11.2, 0.94, 4.8, 7, 0.0625, 0.33, 8.3, 92],
            [11, 105.6, 61.9, 2.9, 4, 1.08, 73, 3.8, 0.68, 2.1, 1, 0.25, 0.42, 3.9, 73],
            [19, 138.9, 68.4, 4.4, 7, 1.96, 111, 7.8, 0.87, 3.5, 5, 0.125, 0.36, 6.5, 86],
            [14, 116.7, 63.5, 3.6, 5, 1.42, 94, 5.1, 0.73, 2.8, 2, 0.25, 0.40, 4.7, 77],
            [23, 143.2, 70.7, 5.3, 8, 2.57, 131, 9.1, 0.92, 4.4, 4, 0.125, 0.34, 7.6, 89],
            [8, 92.4, 57.3, 2.5, 2, 0.81, 58, 3.1, 0.59, 1.6, -1, 0.5, 0.46, 2.9, 69],
            [17, 129.5, 66.6, 4.0, 6, 1.73, 106, 6.9, 0.81, 3.3, 3, 0.25, 0.37, 5.8, 81],
            [25, 147.8, 72.1, 5.6, 9, 2.74, 142, 10.4, 0.93, 4.6, 6, 0.0625, 0.32, 8.0, 91],
        ], columns=train_columns)

        test_columns = [
            "pitch_range",
            "bpm",
            "average_pitch",
            "duration",
            "deviation",
            "note_count",
            "tempo_variation",
            "pitch_entropy",
            "rhythm_complexity",
            "key_signature",
            "shortest_note",
            "average_duration",
            "pitch_deviation",
            "velocity",
        ]
        test_df = pd.DataFrame([
            [10, 101.4, 60.8, 2.7, 3, 1.02, 69, 3.6, 0.65, 1.9, 1, 0.5, 0.43, 3.5],
            [20, 134.6, 68.9, 4.5, 7, 2.11, 115, 7.4, 0.86, 3.6, 5, 0.125, 0.36, 6.7],
            [13, 112.8, 63.1, 3.3, 5, 1.37, 88, 4.9, 0.74, 2.5, 2, 0.25, 0.40, 4.5],
            [26, 149.3, 74.2, 5.9, 9, 2.88, 153, 10.7, 0.95, 4.9, 7, 0.0625, 0.31, 8.5],
            [6, 83.7, 54.6, 2.1, 1, 0.63, 47, 2.4, 0.51, 1.2, -3, 0.5, 0.49, 2.2],
        ], columns=test_columns)

        prompts_output = tmp_path / "prompts.jsonl"
        assert not prompts_output.exists()

        responses_path = tmp_path / "responses"
        responses_path.mkdir()
        assert not any(path.is_file() for path in responses_path.iterdir())

        prefixes_output = tmp_path / "prefixes.json"
        assert not prefixes_output.exists()

        checkpoint_output = tmp_path / "checkpoint.json"
        assert not checkpoint_output.exists()

        pipeline = Pipeline(model=model)
        pipeline.initialize_checkpoint(
            train=train_df,
            test=test_df,
            prompts_output=str(prompts_output),
            responses_path=str(responses_path),
            prefixes_output=str(prefixes_output),
            checkpoint_output=str(checkpoint_output)
        )

        unique_prefixes_before_resume = UniquePrefixes.load(str(prefixes_output))
        prompts_before_resume = PromptInformation.load_all(str(prompts_output))

        assert not any(path.is_file() for path in responses_path.iterdir())

        pipeline.resume_checkpoint(str(checkpoint_output), 2)
        assert len([path for path in responses_path.iterdir() if path.is_file()]) == 2

        pipeline = Pipeline(model=model)
        pipeline.resume_checkpoint(str(checkpoint_output), 1)
        assert len([path for path in responses_path.iterdir() if path.is_file()]) == 3

        pipeline = Pipeline(model=model)
        pipeline.resume_checkpoint(str(checkpoint_output), 10)
        assert len([path for path in responses_path.iterdir() if path.is_file()]) == 5

        unique_prefixes_after_resume = UniquePrefixes.load(str(prefixes_output))
        prompts_after_resume = PromptInformation.load_all(str(prompts_output))

        assert unique_prefixes_after_resume == unique_prefixes_before_resume
        assert prompts_after_resume == prompts_before_resume

        for i in range(5):
            assert (responses_path / f"{i}.jsonl").exists()

        joined_responses_path = tmp_path / "joined_responses.jsonl"
        ResponseInformation.join_files(str(responses_path), str(joined_responses_path))

        loaded_responses = ResponseInformation.load_all(joined_responses_path)
        assert len(loaded_responses) == 5

        verified_prompts = []
        for loaded_response in loaded_responses:
            assert loaded_response.llm_id == pipeline.model_id
            assert len(loaded_response.response.strip()) > 0
            assert loaded_response.response_token_count > 0

            # Since each row in the seed data is different, all prompts should also be different
            assert loaded_response.prompt_information not in verified_prompts
            verified_prompts.append(loaded_response.prompt_information)

            try:
                prediction = float(loaded_response.response)
                assert loaded_response.predicted_number == pytest.approx(prediction)
            except ValueError:
                assert loaded_response.predicted_number == None
