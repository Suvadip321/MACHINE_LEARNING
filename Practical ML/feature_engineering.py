import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class SemanticFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        # No fitting needed – no data statistics used
        return self

    def transform(self, X):
        X = X.copy()

        # BMI Category (medical definition)
        X['BMI_Category'] = pd.cut(
            X['BMI'],
            bins=[0, 18.5, 25, 30, np.inf],
            labels=['Underweight', 'Normal', 'Overweight', 'Obese']
        )

        # Age Group (human life stages)
        X['Age_Group'] = pd.cut(
            X['Age'],
            bins=[0, 25, 35, 45, 60, np.inf],
            labels=['18-25', '26-35', '36-45', '46-60', '60+']
        )

        return X

class StatisticalFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.mean_bmi_ = X['BMI'].mean()
        self.mean_chol_ = X['Cholesterol_mg_dL'].mean()
        self.mean_glucose_ = X['Glucose_mg_dL'].mean()
        return self

    def transform(self, X):
        X = X.copy()

        # Interaction feature
        X['Metabolic_Interaction'] = (
            (X['BMI'] / self.mean_bmi_) *
            (X['Cholesterol_mg_dL'] / self.mean_chol_) *
            (X['Glucose_mg_dL'] / self.mean_glucose_)
        )

        return X