import pandas as pd
from pathlib import Path

class PianoTabDataset():
    def __init__(self, path: Path | str):
        self.path = path
        self.folds = 5

    def get_train_split(self, fold: int, quantized: bool = False) -> pd.DataFrame:
        if fold >= self.folds or fold < 0:
            raise ValueError(f"fold must be in the interval [0,{self.folds - 1}], got {fold}")

        if quantized:
            train_csv = self.path / "folds" / f"{fold}" / "experiment_train_quantized.csv"
        else:
            train_csv = self.path / "folds" / f"{fold}" / "experiment_train.csv"

        return pd.read_csv(train_csv)
        
    def get_test_split(self, fold: int, quantized: bool = False) -> pd.DataFrame:
        if fold >= self.folds or fold < 0:
            raise ValueError(f"fold must be in the interval [0,{self.folds - 1}], got {fold}")

        if quantized:
            test_csv = self.path / "folds" / f"{fold}" / "experiment_test_quantized.csv"
        else:
            test_csv = self.path / "folds" / f"{fold}" / "experiment_test.csv"

        return pd.read_csv(test_csv)

    def get_all_folds(self, quantized: bool = False) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
        '''Grabs all folds and their splits.
        
        Returns:
            A list of tuples where each tuple is formatted as (fold_id, train_split, test_split).
        '''
        all_folds = []
        for i in range(self.folds):
            train_split = self.get_train_split(i, quantized)
            test_split = self.get_test_split(i, quantized)
            fold = (i, train_split, test_split)

            all_folds.append(fold)

        return all_folds