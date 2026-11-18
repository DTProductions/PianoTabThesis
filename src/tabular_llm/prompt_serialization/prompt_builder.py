from abc import ABC, abstractmethod
import pandas as pd

class PromptBuilder(ABC):
    @abstractmethod
    def build_prompt(record: pd.DataFrame) -> tuple[str, dict[str]]:
        '''Builds a prompt from a single inference record.
        
        Args:
            record: Single record dataframe containing the features
            the LLM needs to use to predict a value.
        
        Returns:
            A tuple containing the prompt and its parts, in the format (prompt, parts).
        '''
        raise NotImplementedError()