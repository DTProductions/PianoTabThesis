from research.inference_pipeline.serialization import PromptInformation, GeneratedPrompt, ResponseInformation, UniquePrefixes, InferenceCheckpoint
from pathlib import Path

class TestSerialization:
    def test_single_prompt_info_serialization(self, tmp_path: Path):
        generated_prompt = GeneratedPrompt(
            query="What is the difficulty?",
            sampled_table="this is a table",
            augmentation="These pieces are not that hard.",
            prompt="The full prompt"
        )

        prompt_information = PromptInformation(
            id=1,
            llm_id="google/gemma-2-2b-it",
            generated_prompt=generated_prompt,
            query_token_count=5,
            table_token_count=20,
            augmentation_token_count=7,
            prompt_token_count=32,
        )

        file = str(tmp_path / "prompt_info.json")
        prompt_information.save(file)
        loaded_info = PromptInformation.load_all(file)

        assert prompt_information == loaded_info[0]

    def test_multiple_prompt_info_serializations(self, tmp_path: Path):
        prompt_informations = [
            PromptInformation(
                id=1,
                llm_id="google/gemma-2-2b-it",
                generated_prompt=GeneratedPrompt(
                    query="What is the difficulty?",
                    sampled_table="Table 1",
                    augmentation="These pieces are not that hard.",
                    prompt="Prompt 1"
                ),
                query_token_count=5,
                table_token_count=20,
                augmentation_token_count=7,
                prompt_token_count=32,
            ),
            PromptInformation(
                id=2,
                llm_id="google/gemma-2-2b-it",
                generated_prompt=GeneratedPrompt(
                    query="Predict the grade.",
                    sampled_table="Table 2",
                    augmentation="These pieces are moderately difficult.",
                    prompt="Prompt 2"
                ),
                query_token_count=4,
                table_token_count=20,
                augmentation_token_count=8,
                prompt_token_count=32,
            ),
            PromptInformation(
                id=3,
                llm_id="google/gemma-2-2b-it",
                generated_prompt=GeneratedPrompt(
                    query="Estimate the difficulty.",
                    sampled_table="Table 3",
                    augmentation="These pieces are quite difficult.",
                    prompt="Prompt 3"
                ),
                query_token_count=4,
                table_token_count=20,
                augmentation_token_count=7,
                prompt_token_count=31,
            ),
        ]

        file = str(tmp_path / "prompt_info.json")
        for prompt_information in prompt_informations:
            prompt_information.save(file)

        loaded_infos = PromptInformation.load_all(file)

        assert len(prompt_informations) == len(loaded_infos)
        for prompt_information in prompt_informations:
            assert prompt_information in loaded_infos

    def test_response_info_processing(self):
        prompt_information = PromptInformation(
            id=1,
            llm_id="google/gemma-2-2b-it",
            generated_prompt=GeneratedPrompt(
                query="What is the difficulty?",
                sampled_table="table",
                augmentation="These pieces are not that hard.",
                prompt="this is a prompt"
            ),
            query_token_count=5,
            table_token_count=20,
            augmentation_token_count=7,
            prompt_token_count=32,
        )

        response_information = ResponseInformation.process(
            prompt_information=prompt_information,
            response="9.5",
            response_token_count=3,
            llm_id="google/gemma-2-2b-it"
        )

        assert response_information.prompt_information == prompt_information
        assert response_information.response == "9.5"
        assert response_information.response_token_count == 3
        assert response_information.llm_id == "google/gemma-2-2b-it"
        assert response_information.predicted_number == 9.5

        response_information = ResponseInformation.process(
            prompt_information=prompt_information,
            response="definitely not a number",
            response_token_count=3,
            llm_id="google/gemma-2-2b-it"
        )

        assert response_information.predicted_number == None

    def test_single_response_info_serialization(self, tmp_path: Path):
        prompt_information = PromptInformation(
            id=1,
            llm_id="google/gemma-2-2b-it",
            generated_prompt=GeneratedPrompt(
                query="What is the difficulty?",
                sampled_table="table",
                augmentation="These pieces are not that hard.",
                prompt="this is a prompt"
            ),
            query_token_count=5,
            table_token_count=20,
            augmentation_token_count=7,
            prompt_token_count=32,
        )

        response_information = ResponseInformation.process(
            prompt_information=prompt_information,
            response="9.5",
            response_token_count=3,
            llm_id="google/gemma-2-2b-it"
        )

        file = str(tmp_path / "prompt_info.json")
        response_information.save(file)
        response_infos = ResponseInformation.load_all(file)

        assert response_infos[0] == response_information

    def test_multiple_response_info_serializations(self, tmp_path: Path):
        response_infos = [
            ResponseInformation(
                prompt_information=PromptInformation(
                    id=1,
                    llm_id="google/gemma-2-2b-it",
                    generated_prompt=GeneratedPrompt(
                        query="What is the difficulty?",
                        sampled_table="table 1",
                        augmentation="These pieces are not that hard.",
                        prompt="prompt 1"
                    ),
                    query_token_count=5,
                    table_token_count=20,
                    augmentation_token_count=7,
                    prompt_token_count=32,
                ),
                response = "9.5",
                response_token_count=3,
                llm_id="google/gemma-2-2b-it",
                predicted_number=9.5
            ),
            ResponseInformation(
                prompt_information=PromptInformation(
                    id=2,
                    llm_id="google/gemma-2-2b-it",
                    generated_prompt=GeneratedPrompt(
                        query="What is the difficulty?",
                        sampled_table="table 2",
                        augmentation="These pieces somewhat hard.",
                        prompt="prompt 2"
                    ),
                    query_token_count=5,
                    table_token_count=20,
                    augmentation_token_count=7,
                    prompt_token_count=32,
                ),
                response = "5",
                response_token_count=2,
                llm_id="google/gemma-2-2b-it",
                predicted_number=5
            ),
            ResponseInformation(
                prompt_information=PromptInformation(
                    id=3,
                    llm_id="google/gemma-2-2b-it",
                    generated_prompt=GeneratedPrompt(
                        query="What is the difficulty?",
                        sampled_table="table 3",
                        augmentation="These pieces are really hard.",
                        prompt="prompt 3"
                    ),
                    query_token_count=5,
                    table_token_count=20,
                    augmentation_token_count=7,
                    prompt_token_count=32,
                ),
                response = "10a",
                response_token_count=2,
                llm_id="google/gemma-2-2b-it",
                predicted_number=None
            )
        ]

        file = str(tmp_path / "response_info.jsonl")

        for response_info in response_infos:
            response_info.save(file)

        loaded_infos = ResponseInformation.load_all(file)

        assert len(response_infos) == len(loaded_infos)
        for response_info in response_infos:
            assert response_info in loaded_infos

    def test_unique_prefixes_serialization(self, tmp_path: Path):
        unique_prefixes = UniquePrefixes({"prefix 1", "prexix 2", "prefix 3"})

        file = str(tmp_path / "response_info.json")
        unique_prefixes.save(file)
        loaded_prefixes = unique_prefixes.load(file)

        assert unique_prefixes == loaded_prefixes

    def test_unique_prefixes_add(self):
        unique_prefixes = UniquePrefixes({"prefix 1", "prexix 2", "prefix 3"})
        unique_prefixes.add("this is a prefix")
        assert len(unique_prefixes.prefixes) == 4
        assert "this is a prefix" in unique_prefixes.prefixes

    def test_inference_checkpoint_serialization(self, tmp_path: Path):
        prompts_file = str(tmp_path / "prompts.jsonl")
        prompt_information = PromptInformation(
            id=1,
            llm_id="google/gemma-2-2b-it",
            generated_prompt=GeneratedPrompt(
                query="What is the difficulty?",
                sampled_table="table",
                augmentation="These pieces are not that hard.",
                prompt="this is a prompt"
            ),
            query_token_count=5,
            table_token_count=20,
            augmentation_token_count=7,
            prompt_token_count=32,
        )
        prompt_information.save(prompts_file)
        prompt_information.id = 2
        prompt_information.save(prompts_file)
        prompt_information.id = 3
        prompt_information.save(prompts_file)

        prefixes_file = str(tmp_path / "prefixes.json")
        UniquePrefixes({"prefix 1", "prefix 2", "prefix 3"}).save(prefixes_file)

        responses_path = tmp_path / "responses"
        responses_path.mkdir()

        (responses_path / "1.jsonl").write_text("first response\n", encoding="utf-8")
        (responses_path / "8.jsonl").write_text("second response\n", encoding="utf-8")
        (responses_path / "3.jsonl").write_text("third response\n", encoding="utf-8")

        responses_path = str(responses_path)

        checkpoint = InferenceCheckpoint(
            prompts_file=prompts_file,
            responses_path=responses_path,
            prefixes_file=prefixes_file,
            model_id="gemma-2-2b"
        )

        assert checkpoint._prompts_file == prompts_file
        assert checkpoint._responses_path == responses_path
        assert checkpoint._prefixes_file == prefixes_file

        assert checkpoint.completed_ids == {1, 8, 3}

        save_path = str(tmp_path / "checkpoint.json")
        checkpoint.save(save_path)

        loaded_checkpoint = InferenceCheckpoint.load(save_path)
        assert loaded_checkpoint.model_id == checkpoint.model_id
        assert loaded_checkpoint._responses_path == checkpoint._responses_path
        assert loaded_checkpoint._prompts_file == checkpoint._prompts_file
        assert loaded_checkpoint._prefixes_file == checkpoint._prefixes_file

        assert loaded_checkpoint.prompts == checkpoint.prompts
        assert loaded_checkpoint.unique_prefixes == checkpoint.unique_prefixes

        assert loaded_checkpoint.completed_ids == checkpoint.completed_ids

    def test_inference_checkpoint_saves_response(self, tmp_path: Path):
        prompts_file = str(tmp_path / "prompts.jsonl")
        prompt_information = PromptInformation(
            id=1,
            llm_id="google/gemma-2-2b-it",
            generated_prompt=GeneratedPrompt(
                query="What is the difficulty?",
                sampled_table="table",
                augmentation="These pieces are not that hard.",
                prompt="this is a prompt"
            ),
            query_token_count=5,
            table_token_count=20,
            augmentation_token_count=7,
            prompt_token_count=32,
        )
        prompt_information.save(prompts_file)
        prompt_information.id = 2
        prompt_information.save(prompts_file)
        prompt_information.id = 3
        prompt_information.save(prompts_file)

        prefixes_file = str(tmp_path / "prefixes.json")
        UniquePrefixes({"prefix 1", "prefix 2", "prefix 3"}).save(prefixes_file)

        responses_path = tmp_path / "responses"
        responses_path.mkdir()

        (responses_path / "1.jsonl").write_text("first response\n", encoding="utf-8")
        (responses_path / "8.jsonl").write_text("second response\n", encoding="utf-8")
        (responses_path / "3.jsonl").write_text("third response\n", encoding="utf-8")

        responses_path = str(responses_path)

        checkpoint = InferenceCheckpoint(
            prompts_file=prompts_file,
            responses_path=responses_path,
            prefixes_file=prefixes_file,
            model_id="gemma-2-2b"
        )

        assert checkpoint.completed_ids == {1, 8, 3}

        prompt_information.id = 4
        checkpoint.save_response(
            prompt_info=prompt_information,
            response="This is a new response",
            response_token_count=15,
            llm_id="gemma"
        )

        assert checkpoint.completed_ids == {1, 8, 3, 4}

        expected_response_file = tmp_path / "responses" / "4.jsonl"
        assert expected_response_file.exists()
        assert expected_response_file.is_file()
        
        loaded_response = ResponseInformation.load_all(
            str(expected_response_file)
        )

        assert loaded_response[0].response == "This is a new response"
        assert loaded_response[0].response_token_count == 15
        assert loaded_response[0].llm_id == "gemma"