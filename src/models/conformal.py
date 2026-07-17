"""保形预测"""
import numpy as np

class ConformalPredictor:
    def __init__(self, base_model, scaler, label_encoder):
        self.base_model = base_model
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.calibration_scores = None

    def calibrate(self, X_cal, y_cal, alpha=0.1):
        Xs = self.scaler.transform(X_cal)
        y_enc = self.label_encoder.transform(y_cal)
        if hasattr(self.base_model, 'predict_proba'):
            proba = self.base_model.predict_proba(Xs)
            scores = []
            for i, true_label in enumerate(y_enc):
                scores.append(1 - proba[i, true_label] if true_label < proba.shape[1] else 1.0)
            self.calibration_scores = np.array(scores)
            self.quantile = np.quantile(self.calibration_scores, 1 - alpha)
            print(f"[保形预测] 校准完成: α={alpha}, 分位数={self.quantile:.4f}")
            return True
        return False

    def predict_set(self, X):
        if self.calibration_scores is None: return None
        Xs = self.scaler.transform(X)
        if hasattr(self.base_model, 'predict_proba'):
            proba = self.base_model.predict_proba(Xs)[0]
            prediction_set = []
            for idx, p in enumerate(proba):
                if idx < len(self.label_encoder.classes_):
                    if (1 - p) <= self.quantile:
                        prediction_set.append(int(self.label_encoder.classes_[idx]))
            return sorted(prediction_set)
        return None
