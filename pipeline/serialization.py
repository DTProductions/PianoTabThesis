import pandas as pd
from dataclasses import dataclass, asdict
from pathlib import Path
import json


def table_to_markdown(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)

def generate_prefix(table: str, augmentation_text: str):
    return table + "\n" + augmentation_text


class PredictionQueryBuilder():
    @staticmethod
    def generate_query(record: pd.DataFrame) -> str:
        table_str = table_to_markdown(record)
        return (
            f"Estimate the difficulty of a piano piece that has the following attributes:\n"
            f"{table_str}\n"
            f"Return exactly one real number between 0 and 10, inclusive.\n"
            f"The number may contain a decimal point.\n"
            f"Return nothing except the number.\n"
        )

@dataclass
class GeneratedPrompt:
    '''Serialized prompt'''
    query: str
    sampled_table: str
    augmentation: str
    prompt: str

    '''
    def __init__(self, query: str, sampled_table: pd.DataFrame, augmentation: str):
        self.query = query
        self.sampled_table = table_to_markdown(sampled_table)
        self.augmentation = augmentation

        self.prompt = self._generate_prompt(self.sampled_table, self.augmentation, self.query)
    '''

    @classmethod
    def generate(cls, query: str, sampled_table: pd.DataFrame, augmentation: str) -> "GeneratedPrompt":
        parsed_table = table_to_markdown(sampled_table)
        prompt = cls._generate_prompt(parsed_table, augmentation, query)

        return cls(query=query, sampled_table=parsed_table, augmentation=augmentation, prompt=prompt)

    @classmethod
    def from_dict(cls, data: dict)-> "GeneratedPrompt":
        return cls(**data)
        
    @staticmethod
    def _generate_prompt(table: str, augmentation_text: str, query: str) -> str:
        return "\n".join([table, augmentation_text, query])

@dataclass
class PromptInformation:
    '''Persistence data for a generated prompt.
    
    Attributes:
        id: Numerical identifier for the prompt.
        llm_id: LLM used for generating this prompt.
        generated_prompt: Textual prompt's information.
        query_token_count: Token count for the **query** attribute (calculated with the LLM's tokenizer).
        table_token_count: Token count for the **table** attribute (calculated with the LLM's tokenizer).
        augmentation_token_count: Token count for the **augmentation** attribute (calculated with the LLM's tokenizer).
        prompt_token_count: Token count for the **prompt** attribute (calculated with the LLM's tokenizer).
    '''
    id: int
    llm_id: str
    generated_prompt: GeneratedPrompt
    query_token_count: int
    table_token_count: int
    augmentation_token_count: int
    prompt_token_count: int

    def save(self, file: str) -> None:
        with open(file, "a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(asdict(self), ensure_ascii=False) + "\n")

    def get_prefix(self):
        return generate_prefix(self.generated_prompt.sampled_table, self.generated_prompt.augmentation)

    @classmethod
    def from_dict(cls, data: dict) -> "PromptInformation":
        data["generated_prompt"] = GeneratedPrompt.from_dict(
            data["generated_prompt"]
        )
        return cls(**data)

    @classmethod
    def load_all(cls, file: str) -> list["PromptInformation"]:
        records = []
        with open(file, "r", encoding="utf-8") as input_file:
            for line in input_file:
                record = json.loads(line)

                generated_prompt = cls.from_dict(record)
                records.append(generated_prompt)
        return records

@dataclass
class ResponseInformation:
    '''Stores the data of a single response.
    
    Attributes:
        prompt: Information about the prompt that yielded the response.
        response: Textual response returned by the LLM stripped out of special tokens.
        response_token_count: Token count for the **response** attribute calculated using the LLM's tokenizer.
        llm_id: LLM used to generate this response.
        predicted_number: Detected number in response.
    '''
    prompt_information: PromptInformation
    response: str
    response_token_count: int
    llm_id: str
    predicted_number: float | None

    @classmethod
    def process(cls, prompt_information: PromptInformation, response: str, response_token_count: int, llm_id: str) -> "ResponseInformation":
        try:
            prediction = float(response)
        except ValueError:
            prediction = None

        return cls (
            prompt_information=prompt_information,
            response=response,
            response_token_count=response_token_count,
            llm_id=llm_id,
            predicted_number=prediction
        )

    def save(self, file) -> None:
        with open(file, "a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(asdict(self), ensure_ascii=False) + "\n")

    @classmethod
    def load_all(cls, file: str) -> list["ResponseInformation"]:
        records = []
        with open(file, "r", encoding="utf-8") as input_file:
            for line in input_file:
                record = json.loads(line)

                response_information = cls.from_dict(record)
                records.append(response_information)

        return records

    @classmethod
    def from_dict(cls, data: dict) -> "ResponseInformation":
        data["prompt_information"] = PromptInformation.from_dict(
            data["prompt_information"]
        )
        return cls(**data)
    
    @staticmethod
    def join_files(directory: str, output: str) -> None:
        '''Join all JSONL files in a directory into one file.'''
        output_path = Path(output)

        with open(output_path, "w", encoding="utf-8") as output_file:
            for file in Path(directory).glob("*.jsonl"):
                if file == output_path:
                    continue

                with open(file, "r", encoding="utf-8") as input_file:
                    for line in input_file:
                        output_file.write(line)

@dataclass
class UniquePrefixes:
    '''Stores a set of unique prefixes.
    
    Attributes:
        prefixes: set of unique prefixes. A new set is used if **prefixes=None** during construction.
    '''
    prefixes: set[str]

    def __init__(self, prefixes: set[str]=None):
        '''A new set is used if **prefixes=None**.'''
        if prefixes == None:
            self.prefixes = set()
        else:
            self.prefixes = prefixes

    def add(self, table: str, augmentation: str) -> None:
        prefix = generate_prefix(table, augmentation)
        self.prefixes.add(prefix)

    def save(self, file: str) -> None:
        with open(file, "w", encoding="utf-8") as output_file:
            output_file.write(json.dumps(list(self.prefixes), ensure_ascii=False))

    @classmethod
    def load(cls, file: str) -> "UniquePrefixes":
        loaded_prefixes = []
        with open(file, "r", encoding="utf-8") as input_file:
            loaded_prefixes = json.load(input_file)
        return cls(prefixes=set(loaded_prefixes))

class InferenceCheckpoint:
    '''Stores checkpointing information'''

    def __init__(self, prompts_file: str, responses_path: str, prefixes_file: str, model_id):
        self.prompt_informations = PromptInformation.load_all(prompts_file)
        self.unique_prefixes = UniquePrefixes.load(prefixes_file)
        self.model_id = model_id

        self._prompts_file = prompts_file
        self._prefixes_file = prefixes_file
        self._responses_path = responses_path

        self._load_completed_ids()

    def _load_completed_ids(self) -> None:
        completed_ids = set()

        for response_file in Path(self._responses_path).glob("*.jsonl"):
            file_id = response_file.stem

            if file_id.isdigit():
                completed_ids.add(int(file_id))

        self.completed_ids =  completed_ids

    def save_response(self, prompt_info: PromptInformation, response: str, response_token_count: int, llm_id: str):
        response_info = ResponseInformation.process(
            prompt_information=prompt_info,
            response=response,
            response_token_count=response_token_count,
            llm_id=llm_id)
        response_info.save(str(Path(self._responses_path) / f"{response_info.prompt_information.id}.jsonl"))
        self.completed_ids.add(response_info.prompt_information.id)

    @classmethod
    def load(cls, file: str) -> "InferenceCheckpoint":
        with open(file, "r", encoding="utf-8") as input_file:
            state = json.load(input_file)

        checkpoint = cls(
            prompts_file=state["prompts_file"],
            responses_path=state["responses_path"],
            prefixes_file=state["prefixes_file"],
            model_id=state["model_id"],
        )

        return checkpoint

    def save(self, file: str) -> None:
        saved_info = {
            "model_id": self.model_id,
            "prompts_file": self._prompts_file,
            "responses_path": self._responses_path,
            "prefixes_file": self._prefixes_file,
        }

        with open(file, "w", encoding="utf-8") as output_file:
            json.dump(saved_info, output_file, ensure_ascii=False, indent=4)