from abc import ABC, abstractmethod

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
