from abc import ABC, abstractmethod

class Encoder(ABC):
    @abstractmethod
    def encode(self, data: str|list[str]) -> list[list[float]] | list[float]:
        raise NotImplementedError()

    @abstractmethod
    def get_dimension(self) -> int:
        raise NotImplementedError()