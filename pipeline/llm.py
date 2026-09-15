
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, StaticCache
from llama_cpp import Llama
from abc import ABC, abstractmethod
import torch
import copy
import json

class LLMClient(ABC):
    @abstractmethod
    def get_token_count(self, text: str) -> int:
        raise NotImplementedError()

    @abstractmethod
    def truncate_text(self, text: str, token_limit: int) -> str:
        raise NotImplementedError()

    @abstractmethod
    def prompt(self, text: str) -> str:
        raise NotImplementedError()


class TransformersLLMClient(LLMClient):
    def __init__(self, model_id: str, use_4_bit_quantization=False):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        if use_4_bit_quantization:
            quantization_config = BitsAndBytesConfig(load_in_4bit=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quantization_config, device_map="auto")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")
        
    def get_token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate_text(self, text: str, token_limit: int) -> str:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return self.tokenizer.decode(tokens[:token_limit], skip_special_tokens=True)

    def prompt(self, text: str) -> str:
        messages = [
            {"role": "user", "content": text}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.model.device)

        output_tokens = self.model.generate(**inputs, do_sample=False, max_new_tokens=20, cache_implementation="static")
        output_tokens = output_tokens[0][len(inputs.input_ids[0]):]

        return self.tokenizer.decode(output_tokens, skip_special_tokens=True)

    def set_prefix_cache(self, prefix: list[int]) -> None:
        '''Sets the cached prefix.
        
        Args:
            prefix: The list of tokens to cache.
        '''
        prefix_cache = StaticCache(config=self.model.config, max_cache_len=8000)

        input_ids = torch.tensor([prefix], device=self.model.device)
        attention_mask = torch.ones_like(input_ids, device=self.model.device)

        with torch.no_grad():
            self.prefix_cache = self.model(input_ids=input_ids, attention_mask=attention_mask, past_key_values = prefix_cache).past_key_values
            self.prefix = torch.tensor(
                [prefix],
                device=self.model.device
            )

    def prefix_prompt(self, prompt: str) -> str:
        '''Prompts the LLM using prefix caching.
        
        If the prompt's tokens do not match the currently cached prefix
        then normal inference is used.

        Args:
            prompt: The prompt to send to the LLM.
        
        Returns:
            The LLM's response.
        '''
        templated_tokens = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt"
        ).to(self.model.device)

        if not torch.equal(templated_tokens[:, :self.prefix.shape[1]], self.prefix):
            print("Prompt does not match the prefix. Using normal inference.")
            return self.prompt(prompt)

        attention_mask = torch.ones_like(templated_tokens, device=self.model.device)
        past_key_values = copy.deepcopy(self.prefix_cache)

        output_tokens = self.model.generate(input_ids=templated_tokens, attention_mask=attention_mask, past_key_values=past_key_values, max_new_tokens=20)
        output_tokens = output_tokens[0][templated_tokens.shape[1]:]

        response = self.tokenizer.decode(output_tokens, skip_special_tokens=True)
        return response

    def cache_prefix(self, prompts: list[str], save_path: str | None = None) -> None:
        '''Finds a common prefix of tokens amongst **prompts** and caches it for posterior inferences with
        **prefix_prompt**.

        This method overrides previous caches if called multiple times.

        Args:
            prompts: The prompts from which to extract a token prefix.
            save_path: Path to save the detected prefix.
        '''
        templated_prompts = []

        for prompt in prompts:
            tokens = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
            templated_prompts.append(tokens)

        common_prefix = self.find_common_prefix(templated_prompts)

        if save_path != None:
            saved_info = {"templated_prefix": common_prefix, "templated_prefix_token_count": len(common_prefix)}
            with open(save_path, "w", encoding="utf-8") as tokens_file:
                json.dump(saved_info, tokens_file, ensure_ascii=False, indent=4)
            print(f"Prefix tokens saved to: {save_path}")

        print(f"Common prefix token count: {len(common_prefix)}")
        self.set_prefix_cache(common_prefix)

    @staticmethod
    def find_common_prefix(prompts: list[list[int]]) -> list[int]:
        '''Finds a common token prefix amongst **prompts**.
        
        Args:
            prompts: The tokenized prompts.
        Returns:
            A list containing the common prefix's tokens.
        '''
        prefix = prompts[0]

        for tokens in prompts[1:]:
            length = min(len(prefix), len(tokens))

            i = 0
            while i < length and prefix[i] == tokens[i]:
                i += 1

            prefix = prefix[:i]

        return prefix

class LlamaLLMClient(LLMClient):
    def __init__(self, model_path: str):
        self.model = Llama(
            model_path=model_path,
            n_ctx=0,
            verbose=False,
        )

    def get_token_count(self, text: str) -> int:
        return len(self.model.tokenize(text.encode("utf-8")))

    def truncate_text(self, text: str, token_limit: int) -> str:
        tokens = self.model.tokenize(text.encode("utf-8"))
        tokens = tokens[:token_limit]

        truncated_bytes = self.model.detokenize(tokens)
        try:
            return truncated_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            print(f"UTF-8 decoding error while truncating text")

        return truncated_bytes.decode("utf-8", errors="ignore")

    def prompt(self, text: str) -> str:
        messages = [
            {"role": "user", "content": text}
        ]

        output = self.model.create_chat_completion(messages=messages, temperature=0, max_tokens=100)
        return output["choices"][0]["message"]["content"]

    def close(self) -> None:
        '''Not calling this before the application ends yields the bug described in
        https://github.com/abetlen/llama-cpp-python/issues/1610
        '''
        self.model.close()
