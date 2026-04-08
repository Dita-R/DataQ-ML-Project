import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from featureState import state_manager


class QualityProcessor:
    def __init__(self, df):
        self.df = df

    def calculate_quality_scores(self):
        active_cols = state_manager.get_active_columns()
        analysis_df = pd.DataFrame()

        for col in active_cols:
            user_type = state_manager.get_column_type(col)
            if user_type == "Numerical":
                analysis_df[col] = pd.to_numeric(self.df[col], errors='coerce')
            else:
                analysis_df[col] = self.df[col].astype('category').cat.codes

        analysis_df = analysis_df.dropna(axis=1)

        if analysis_df.empty:
            return {"report": ["No valid data selected."], "total_outliers": 0}

        model = IsolationForest(contamination=0.1, random_state=42)
        preds = model.fit_predict(analysis_df)

        outlier_indices = self.df.index[preds == -1].tolist()

        report = [
            f"Analyzed {len(analysis_df.columns)} features.",
            f"Detected {len(outlier_indices)} statistical anomalies (Noise)."
        ]

        return {
            "report": report,
            "total_outliers": len(outlier_indices),
            "indices": outlier_indices
        }

    def get_flagged_rows(self, outlier_indices):
        return self.df.loc[outlier_indices]

    def get_cleaned_data(self, outlier_indices):
        return self.df.drop(index=outlier_indices)