from inference_pipeline.llm import TransformersLLMClient
import pytest

class TestTransformersLLMClient:
    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_prefix_prompt_matches_normal_prompt(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)

        prefix = "Here is a table containing piano difficulty information:\n..."# * 200

        prompts = [
            prefix + "\nWhat is the difficulty of piece TOTALLY RNADOM THINGS OVER HEREA?",
            prefix + "\nWhat is the difficulty of piece B anything at this point to test?",
            prefix + "\nWhat is the difficulty of piece How many tokens are HEEEEEEREEERERE?",
        ]

        print(llm_client.get_token_count(prompts[0]))

        llm_client.cache_prefix(prompts)

        for prompt in prompts:
            assert llm_client.prefix_prompt(prompt) == llm_client.prompt(prompt)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_cache_prefix_multiple_calls(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)

        prefix = "Here is a table containing piano difficulty information:\n..."

        prompts = [
            prefix + "\nWhat is the difficulty of piece A?",
            prefix + "\nWhat is the difficulty of piece B?",
            prefix + "\nWhat is the difficulty of piece C?",
        ]

        llm_client.cache_prefix(prompts)

        new_prefix = "This is a piano difficulty prediction task."

        new_prompts = [
            new_prefix + "\nPredict piece A.",
            new_prefix + "\nPredict piece B.",
            new_prefix + "\nPredict piece C.",
        ]

        llm_client.cache_prefix(new_prompts)

        for new_prompt in new_prompts:
            assert llm_client.prefix_prompt(new_prompt) == llm_client.prompt(new_prompt)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_cache_prefix_multiple_calls_with_inference_in_between(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)
        
        prefix = "Here is a table containing piano difficulty information:\n..."

        prompts = [
            prefix + "\nWhat is the difficulty of piece A?",
            prefix + "\nWhat is the difficulty of piece B?",
            prefix + "\nWhat is the difficulty of piece C?",
        ]

        llm_client.cache_prefix(prompts)

        for prompt in prompts:
            assert llm_client.prefix_prompt(prompt) == llm_client.prompt(prompt)

        new_prefix = "This is a piano difficulty prediction task."

        new_prompts = [
            new_prefix + "\nPredict piece A.",
            new_prefix + "\nPredict piece B.",
            new_prefix + "\nPredict piece C.",
        ]

        llm_client.cache_prefix(new_prompts)

        for new_prompt in new_prompts:
            assert llm_client.prefix_prompt(new_prompt) == llm_client.prompt(new_prompt)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_truncate_text_with_text_above_limit(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)

        text = "Hello, world! This is a longer text."
        truncated_text = llm_client.truncate_text(text, 1)

        assert text != truncated_text
        assert len(text) > len(truncated_text)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_truncate_text_with_text_below_limit(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)
        assert llm_client.truncate_text("Hello, world!", 500) == "Hello, world!"