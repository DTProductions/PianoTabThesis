from abc import ABC, abstractmethod

class TableAugmenter(ABC):

    @abstractmethod
    def augment(self) -> str:
        raise NotImplementedError()