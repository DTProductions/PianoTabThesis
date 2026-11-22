import pandas as pd
from tabular_llm.augmentation.impl.statistics_augmenter import StatisticsTableAugmenter
from tabular_llm.sampling.impl.semantic_sampler import SemanticSampler
from research.inference_pipeline.serialization import UniquePrefixes, PromptInformation, GeneratedPrompt, InferenceCheckpoint
from tabular_llm.storage.impl.qdrant_vector_store import QdrantTableVectorStore
from llm_engine.embeddings.impl.sentence_transformers import SentenceTransformersEncoder
from datetime import datetime
from llm_engine.client.impl.transformers_llm_client import TransformersLLMClient
from tabular_llm.prompt_serialization.impl.tap4llm import TAP4LLMPromptBuilder

class Pipeline:
    def __init__(self, model: str, use_4_bit_quantization: bool = False):
        self.llm_client = TransformersLLMClient(model, use_4_bit_quantization)
        self.model_id = model

    def initialize_checkpoint(self,
                              train: pd.DataFrame,
                              test: pd.DataFrame,
                              prompts_output: str,
                              responses_path: str,
                              prefixes_output: str,
                              checkpoint_output: str) -> None:
        '''Generates all prompts and sets up an initial checkpoint for inference.
        
        Args:
            train: Dataframe containing the train split.
            test: Dataframe containing the test split.
            prompts_output: The file where the generated prompts will be saved to.
            responses_path: The directory where the LLM's responses will be saved to.
            prefixes_output: The file where the detected prefixes across all prompts will be stored.
            checkpoint_output: The file where the checkpoint data will be saved to.
        '''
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
        '''Resumes inference given a saved checkpoint.

        Args:
            checkpoint_path: The checkpoint to resume.
            max_items: Number of items to process during this call.
                If set to none, processing will keep going until all data has been processed.
        '''
        checkpoint = InferenceCheckpoint.load(checkpoint_path)
        if checkpoint.model_id != self.model_id:
            raise ValueError("Checkpoint model does not match the pipeline model.")

        print("Generating responses")
        self.batched_inference(checkpoint, max_items)

    def generate_prompts(self, train_df: pd.DataFrame, test_df: pd.DataFrame, output: str, prefixes_output: str) -> None:
        '''Generates prompts based on TAP4LLM's approach.

        All data in the dataframes must be numerical.

        Args:
            train_df: The train split data.
            test_df: The test split data.
            output: The file where the prompts will be saved to.
            prefixes_output: The file where the detected prefixes across all prompts will be saved to.
        '''

        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder)
        vector_store.load_table(train_df)
        
        augmenter = StatisticsTableAugmenter(train_df)
        sampler = SemanticSampler(vector_store)

        # 8192 is the token limit for gemma-2-2b-it.
        # This value is used to ensure a fair comparison amongst all LLMs,
        # given that gemma-2-2b-it has the smallest context window amongst the evaluated models.
        prompt_builder = TAP4LLMPromptBuilder(sampler, augmenter, self.llm_client, 8192, 2500)

        unique_prefixes = UniquePrefixes()
        for i in range(len(test_df)):
            # iloc[[i]] used to ensure DataFrame is returned instead of Series
            single_record_df = test_df.iloc[[i]]

            prompt, parts = prompt_builder.build_prompt(single_record_df)
            generated_prompt = GeneratedPrompt(
                                query=parts["query"],
                                sampled_table=parts["sampled_table"],
                                augmentation=parts["augmentation"],
                                prompt=prompt
                            )
            
            unique_prefixes.add(generated_prompt.get_prefix())

            prompt_info = PromptInformation(
                id=i,
                llm_id=self.model_id,
                generated_prompt=generated_prompt,
                query_token_count=self.llm_client.get_token_count(generated_prompt.query),
                table_token_count=self.llm_client.get_token_count(generated_prompt.sampled_table),
                augmentation_token_count=self.llm_client.get_token_count(generated_prompt.augmentation),
                prompt_token_count=self.llm_client.get_token_count(generated_prompt.prompt)
            )

            prompt_info.save(output)
            print(f"{datetime.now().strftime("%H:%M:%S")}\t{i + 1} prompt(s) processed out of {len(test_df)}")
        
        unique_prefixes.save(prefixes_output)
        
        print(f"Unique prefixes (table + augmentation) taken from table: {len(unique_prefixes.prefixes)}")

    def batched_inference(self, checkpoint: InferenceCheckpoint, max_items: int | None = None) -> None:
        '''Sends the generated prompts for the LLM for inference.

        This function uses an optimized batched inference, whereby the prompts are
        grouped by their tokenized prefix and inference is executed using prefix caching.
        
        Args:
            checkpoint: The checkpoint used to resume/start the inference.
            max_items: Number of items to process during this call.
                If set to none, processing will keep going until all data has been processed.
        '''
        prefix_groups = {prefix: [] for prefix in checkpoint.unique_prefixes.prefixes}

        for prompt_information in checkpoint.prompts:
            prefix_groups[prompt_information.generated_prompt.get_prefix()].append(prompt_information)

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
                if max_items is not None and processed_items_count >= max_items:
                    return
