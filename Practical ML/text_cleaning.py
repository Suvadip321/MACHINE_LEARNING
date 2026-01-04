import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        if self.columns:
            for col in self.columns:
                if col in X.columns and X[col].dtype == 'object':
                    X[col] = X[col].str.lower().str.strip()
                    X[col] = X[col].replace({
                        'female': 'Female', 'f': 'Female',
                        'male': 'Male', 'm': 'Male'
                    })
        return X