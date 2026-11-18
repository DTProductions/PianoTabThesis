from abc import ABC, abstractmethod

class Feature[T](ABC):
	@abstractmethod
	def extract() -> T:
		raise NotImplementedError()