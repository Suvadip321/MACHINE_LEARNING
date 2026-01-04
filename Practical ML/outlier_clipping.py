import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class OutlierClipper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None, lower_quantile=0.01, upper_quantile=0.99):
        self.columns = columns
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.bounds_ = {}
    
    def fit(self, X, y=None):
        X = X.copy()
        if self.columns:
            for col in self.columns:
                if col in X.columns:
                    self.bounds_[col] = {
                        'lower': X[col].quantile(self.lower_quantile),
                        'upper': X[col].quantile(self.upper_quantile)
                    }
        return self
    
    def transform(self, X):
        X = X.copy()
        for col, bounds in self.bounds_.items():
            if col in X.columns:
                X[col] = X[col].clip(lower=bounds['lower'], upper=bounds['upper'])
        return X