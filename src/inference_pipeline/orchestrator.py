import pandas as pd
from inference_pipeline.augmentation import TableAugmenter
from inference_pipeline.sampling import TableSampler
from inference_pipeline.serialization import UniquePrefixes, PromptInformation, GeneratedPrompt, InferenceCheckpoint, generate_query
from inference_pipeline.vectors import QdrantTableVectorStore, SentenceTransformersEncoder
from datetime import datetime
from inference_pipeline.llm import TransformersLLMClient

class Pipeline():
    def __init__(self, model: str, use_4_bit_quantization=False):
        self.llm_client = TransformersLLMClient(model, use_4_bit_quantization)
        self.model_id = model
        encoder = SentenceTransformersEncoder()

        self.vector_store = QdrantTableVectorStore(encoder)

        self.augmenter = TableAugmenter(self.llm_client)
        self.sampler = TableSampler(self.llm_client, self.vector_store)

    def initialize_checkpoint(self, train: pd.DataFrame, test: pd.DataFrame, prompts_output: str, responses_path: str, prefixes_output: str, checkpoint_output: str):
        print("Generating prompts")
        self.generate_prompts(train, test, prompts_output, prefixes_output)
        checkpoint = InferenceCheckpoint(
            prompts_file=prompts_output,
            responses_path=responses_path,
            prefixes_file=prefixes_output,
            model_id=self.model_id
        )
        checkpoint.save(checkpoint_output)

    def resume_checkpoint(self, checkpoint_path: str, max_items: int | None = None):
        '''If max_items is set to none processing will keep going until all data has been processed'''
        checkpoint = InferenceCheckpoint.load(checkpoint_path)
        if checkpoint.model_id != self.model_id:
            print("Warning: checkpoint model does not match the pipeline model.")

        print("Generating responses")
        self.batched_inference(checkpoint, max_items)

    def generate_prompts(self, train_df: pd.DataFrame, test_df: pd.DataFrame, output: str, prefixes_output: str) -> None:
        '''All data in the dataframes must be numerical'''
        #train_df = pd.read_csv(train_csv).drop(columns=["piece"])
        #test_df = pd.read_csv(test_csv).drop(columns=["piece", "ps_grade"])

        self.vector_store.load_table(train_df)

        # Augmentation
        augmentation_text = self.augmenter.augment(train_df, 2500)
        augmentation_token_count = self.llm_client.get_token_count(augmentation_text)

        # Used to approximate a 4:6 token ratio between sample and augmentation, respectively
        sample_token_limit = int((augmentation_token_count * 4) / 6)

        # Sampling
        unique_prefixes = UniquePrefixes()
        for i in range(len(test_df)):
            # iloc[[i]] used to ensure DataFrame is returned instead of Series
            single_record_df = test_df.iloc[[i]]
            query = generate_query(single_record_df)

            sampled_table = self.sampler.sample(query, sample_token_limit)

            generated_prompt = GeneratedPrompt.generate(query, sampled_table, augmentation_text)

            unique_prefixes.add(generated_prompt.sampled_table, generated_prompt.augmentation)

            # 8192 is the token limit for gemma-2-2b-it
            if self.llm_client.get_token_count(generated_prompt.prompt) > 8192:
                print(f"Truncated {i}")
                generated_prompt.prompt = self.llm_client.truncate_text(generated_prompt.prompt, 8192)

            prompt_info = PromptInformation(
                id=i,
                llm_id=self.model_id,
                generated_prompt=generated_prompt,
                query_token_count=self.llm_client.get_token_count(generated_prompt.query),
                table_token_count=self.llm_client.get_token_count(generated_prompt.sampled_table),
                augmentation_token_count=augmentation_token_count,
                prompt_token_count=self.llm_client.get_token_count(generated_prompt.prompt)
            )

            prompt_info.save(output)
            print(f"{datetime.now().strftime("%H:%M:%S")}\t{i + 1} prompt(s) processed out of {len(test_df)}")
        
        unique_prefixes.save(prefixes_output)
        
        print(f"Unique prefixes (table + augmentation) taken from table: {len(unique_prefixes.prefixes)}")

    def batched_inference(self, checkpoint: InferenceCheckpoint, max_items: int | None = None) -> None:
        prefix_groups = {prefix: [] for prefix in checkpoint.unique_prefixes.prefixes}

        for prompt_information in checkpoint.prompt_informations:
            prefix_groups[prompt_information.get_prefix()].append(prompt_information)

        processed_items_count = 0
        for prefix in prefix_groups:
            self.llm_client.cache_prefix([prompt_info.generated_prompt.prompt for prompt_info in prefix_groups[prefix]])

            for prompt_info in prefix_groups[prefix]:
                if prompt_info.id in checkpoint.completed_ids:
                    continue

                response = self.llm_client.prefix_prompt(prompt_info.generated_prompt.prompt)
                checkpoint.save_response(
                    prompt_info=prompt_info,
                    response=response,
                    response_token_count=self.llm_client.get_token_count(response),
                    llm_id=self.model_id
                )

                print(f"{datetime.now().strftime("%H:%M:%S")}\tid {prompt_info.id} processed")

                processed_items_count += 1
                if max_items != None and processed_items_count >= max_items:
                    return
