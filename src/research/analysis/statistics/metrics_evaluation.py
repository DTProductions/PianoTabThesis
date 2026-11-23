from scipy.stats import spearmanr

class MetricsEvaluator:
    def __init__(self, predictions: list[tuple[float | None, float]]):
        '''
        Args:
            predictions: list of tuples in the format (prediction, expected)
        '''
        self.predictions = predictions
    
    def mse(self) -> float:
        squared_differences = []
        for prediction, expected_difficulty in self.predictions:
            if prediction is not None:
                squared_differences.append((expected_difficulty - prediction)**2)

        mse = sum(squared_differences) / len(squared_differences)
        return mse

    def mae(self) -> float:
        absolute_differences = []
        for prediction, expected_difficulty in self.predictions:
            if prediction is not None:
                absolute_differences.append(abs(expected_difficulty - prediction))

        mae = sum(absolute_differences) / len(absolute_differences)
        return mae

    def accuracy_within_1(self) -> float:
        within_1 = 0
        total = 0
        for prediction, expected_difficulty in self.predictions:
            if prediction is not None:
                if abs(expected_difficulty - prediction) <= 1:
                    within_1 += 1
                total += 1

        accuracy = within_1 / total
        return accuracy

    def spearmanr(self) -> float:
        predictions = []
        expected = []
        for prediction, expected_difficulty in self.predictions:
            if prediction is not None:
                predictions.append(prediction)
                expected.append(expected_difficulty)

        return spearmanr(predictions, expected).statistic

    def unique_predictions(self) -> set[float]:
        unique_predictions = set()
        for prediction, _ in self.predictions:
            if prediction is not None:
                unique_predictions.add(prediction)

        return unique_predictions

    def invalid_responses(self) -> int:
        invalid_count = 0
        for prediction, _ in self.predictions:
            if prediction is None:
                invalid_count += 1

        return invalid_count
