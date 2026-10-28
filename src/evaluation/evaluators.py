import pandas as pd
from inference_pipeline.serialization import ResponseInformation, generate_query
from scipy.stats import spearmanr

class MetricsEvaluator:
    def __init__(self, predictions: list[tuple[float | None, float]]):
        '''
        Args:
            predictions: list of tuples in the format (prediction, expected)
        '''
        self.predictions = predictions

    @classmethod
    def from_reviewed_responses(cls, test_csv: str, reviewed_responses: str) -> "MetricsEvaluator":
        test_df = pd.read_csv(test_csv)
        responses = ResponseInformation.load_all(reviewed_responses)
        print(f"{len(responses)} responses loaded")

        predictions = []
        for response in responses:
            single_record_df = test_df.iloc[[response.prompt_information.id]]
            expected_difficulty = single_record_df["difficulty"].iloc[0]

            dropped_df = single_record_df.drop(columns=["difficulty", "piece"])
            # Used to ensure that pandas' indexing is correct
            if generate_query(dropped_df) != response.prompt_information.generated_prompt.query:
                raise ValueError("Generated query does not match the expected query. Wrong indexing detected")
            
            predictions.append((response.predicted_number, expected_difficulty))

        return cls(predictions)

    @classmethod
    def from_mean(cls, test_csv: str, train_csv: str) -> "MetricsEvaluator":
        test_df = pd.read_csv(test_csv)
        train_df = pd.read_csv(train_csv)

        mean_difficulty = train_df["difficulty"].mean()

        predictions = [(mean_difficulty, expected) for expected in test_df["difficulty"]]
        return cls(predictions)
    
    @classmethod
    def from_most_frequent_grade(cls, test_csv: str, train_csv: str) -> "MetricsEvaluator":
        test_df = pd.read_csv(test_csv)
        train_df = pd.read_csv(train_csv)

        most_frequent_level = train_df["difficulty"].mode()[0]

        predictions = [(most_frequent_level, expected) for expected in test_df["difficulty"]]
        return cls(predictions)

    def mse(self) -> float:
        squared_differences = []
        for prediction, expected_difficulty in self.predictions:
            if prediction != None:
                squared_differences.append((expected_difficulty - prediction)**2)

        mse = sum(squared_differences) / len(squared_differences)
        return mse

    def mae(self) -> float:
        absolute_differences = []
        for prediction, expected_difficulty in self.predictions:
            if prediction != None:
                absolute_differences.append(abs(expected_difficulty - prediction))

        mae = sum(absolute_differences) / len(absolute_differences)
        return mae

    def accuracy_within_1(self) -> float:
        within_1 = 0
        total = 0
        for prediction, expected_difficulty in self.predictions:
            if prediction != None:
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
            if prediction != None:
                unique_predictions.add(prediction)

        return unique_predictions

    def invalid_responses(self) -> int:
        invalid_count = 0
        for prediction, _ in self.predictions:
            if prediction == None:
                invalid_count += 1

        return invalid_count
