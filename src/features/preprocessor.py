from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class TabularPreprocessor:
    scale: bool = False
    winsor_low: float = 0.01
    winsor_high: float = 0.99

    def __post_init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler(with_mean=True, with_std=True) if self.scale else None
        self.low_bounds_: np.ndarray | None = None
        self.high_bounds_: np.ndarray | None = None
        self.columns_: list[str] | None = None

    def fit(self, x: pd.DataFrame) -> "TabularPreprocessor":
        if x.empty:
            raise ValueError("Cannot fit preprocessor on empty dataframe")
        self.columns_ = list(x.columns)

        self.low_bounds_ = x.quantile(self.winsor_low).to_numpy(dtype=float)
        self.high_bounds_ = x.quantile(self.winsor_high).to_numpy(dtype=float)

        x_clipped = self._clip_array(x.to_numpy(dtype=float, copy=True))
        x_imputed = self.imputer.fit_transform(x_clipped)
        if self.scaler is not None:
            self.scaler.fit(x_imputed)
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        if list(x.columns) != self.columns_:
            raise ValueError("Input columns do not match fitted preprocessor columns")

        x_arr = x.to_numpy(dtype=float, copy=True)
        x_clipped = self._clip_array(x_arr)
        x_imputed = self.imputer.transform(x_clipped)
        if self.scaler is not None:
            return self.scaler.transform(x_imputed)
        return x_imputed

    def fit_transform(self, x: pd.DataFrame) -> np.ndarray:
        return self.fit(x).transform(x)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)

    @staticmethod
    def load(path: str | Path) -> "TabularPreprocessor":
        return joblib.load(path)

    def _clip_array(self, x_arr: np.ndarray) -> np.ndarray:
        if self.low_bounds_ is None or self.high_bounds_ is None:
            raise ValueError("Preprocessor winsor bounds are not fitted")
        return np.clip(x_arr, self.low_bounds_, self.high_bounds_)

    def _check_fitted(self) -> None:
        if self.columns_ is None or self.low_bounds_ is None or self.high_bounds_ is None:
            raise ValueError("Preprocessor is not fitted")
