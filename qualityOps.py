import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from featureState import state_manager


class QualityProcessor:
    def __init__(self, df):
        self.df = df

    def calculateScores(self):
        activeCol = state_manager.get_active_columns()
        analyzeDF = pd.DataFrame()

        for col in activeCol:
            userT = state_manager.get_column_type(col)
            if userT == "Numerical":
                analyzeDF[col] = pd.to_numeric(self.df[col], errors='coerce')
            else:
                analyzeDF[col] = self.df[col].astype('category').cat.codes

        analyzeDF = analyzeDF.dropna(axis=1)

        if analyzeDF.empty:
            return {"report: No Data, total outliers: 0"}

        model = IsolationForest(contamination=0.1, random_state=42)
        preds = model.fit_predict(analyzeDF)

        outliers = self.df.index[preds == -1].tolist()

        report = [
            f"Analyzed {len(analyzeDF.columns)} features.",
            f"Detected {len(outliers)} Noise."
        ]

        return {
            "report": report,
            "totalOutliers": len(outliers),
            "indices": outliers
        }

    def returnFRows(self, outliers):
        return self.df.loc[outliers]

    def returnCleanCSV(self, outliers):
        return self.df.drop(index=outliers)