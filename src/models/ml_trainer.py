"""ML训练器 v2.0"""
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import brier_score_loss

from src.analysis.statistical_tests import StatisticalTests

RANDOM_STATE = 42
PERMUTATION_TESTS = 200
SIGNIFICANCE_LEVEL = 0.01

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

class MLTrainerV2:
    def __init__(self):
        self.models = {}
        self.scaler = None
        self.label_encoder = None
        self.is_trained = False
        self.significance_results = {}
        self.cv_scores = {}
        self.brier_scores = {}

    def train(self, X_train, y_train, X_test, y_test, run_permutation=True):
        print(f"[ML v2] 训练 {len(X_train)}条 | 验证 {len(X_test)}条")
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X_train)
        Xt = self.scaler.transform(X_test)
        self.label_encoder = LabelEncoder()
        y_train_enc = self.label_encoder.fit_transform(y_train)
        y_test_enc = self.label_encoder.transform(y_test)
        n_classes = len(self.label_encoder.classes_)
        random_baseline = 1.0 / n_classes
        print(f"[ML v2] 类别数: {n_classes}, 随机基线: {random_baseline:.4f}")

        defs = [
            ('RandomForest', RandomForestClassifier, {'n_estimators': 200, 'random_state': RANDOM_STATE, 'max_depth': 5, 'min_samples_leaf': 10}),
            ('GradientBoosting', GradientBoostingClassifier, {'n_estimators': 100, 'random_state': RANDOM_STATE, 'max_depth': 3, 'min_samples_leaf': 10}),
            ('MLP', MLPClassifier, {'hidden_layer_sizes': (64, 32), 'max_iter': 500, 'random_state': RANDOM_STATE, 'alpha': 0.01}),
            ('LogisticRegression', LogisticRegression, {'max_iter': 1000, 'random_state': RANDOM_STATE, 'C': 0.1, 'multi_class': 'multinomial'}),
            ('KNN', KNeighborsClassifier, {'n_neighbors': min(15, len(X_train)//10)}),
        ]
        if XGBOOST_AVAILABLE:
            defs.append(('XGBoost', xgb.XGBClassifier, {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'random_state': RANDOM_STATE, 'eval_metric': 'mlogloss', 'min_child_weight': 10}))

        print("[ML v2] 训练中...")
        for name, model_class, params in defs:
            try:
                model = model_class(**params)
                model.fit(Xs, y_train_enc)
                cv_scores = cross_val_score(model, Xs, y_train_enc, cv=3, scoring='accuracy')
                cv_mean, cv_std = np.mean(cv_scores), np.std(cv_scores)
                test_acc = model.score(Xt, y_test_enc)
                brier = 1.0
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(Xt)
                    y_test_onehot = np.zeros((len(y_test_enc), n_classes))
                    for idx, val in enumerate(y_test_enc):
                        if val < n_classes: y_test_onehot[idx, val] = 1
                    brier = brier_score_loss(y_test_onehot.ravel(), y_proba.ravel())

                if run_permutation and len(X_train) > 100:
                    real_score, perm_scores, p_value = StatisticalTests.permutation_test(
                        model_class, params, Xs[:min(500, len(Xs))], y_train_enc[:min(500, len(y_train_enc))], 
                        n_permutations=PERMUTATION_TESTS, cv_folds=3
                    )
                    self.significance_results[name] = {'real_score': real_score, 'perm_mean': np.mean(perm_scores), 'p_value': p_value, 'significant': p_value < SIGNIFICANCE_LEVEL}
                    sig_marker = "✓" if p_value < SIGNIFICANCE_LEVEL else "✗"
                    print(f"  {sig_marker} {name:18s} CV:{cv_mean:.4f}±{cv_std:.4f} | Test:{test_acc:.4f} | Brier:{brier:.4f} | 置换p={p_value:.4f}")
                else:
                    print(f"  ✓ {name:18s} CV:{cv_mean:.4f}±{cv_std:.4f} | Test:{test_acc:.4f} | Brier:{brier:.4f}")

                self.models[name] = model
                self.cv_scores[name] = (cv_mean, cv_std)
                self.brier_scores[name] = brier
            except Exception as e:
                print(f"  ✗ {name:18s} 失败: {e}")

        self.is_trained = len(self.models) > 0
        return len(self.models) > 0

    def predict(self, model_name, X_latest):
        if not self.is_trained or model_name not in self.models: return None
        X = self.scaler.transform(X_latest)
        pred_enc = self.models[model_name].predict(X)[0]
        return int(self.label_encoder.inverse_transform([pred_enc])[0])

    def predict_batch(self, model_name, X_batch):
        if not self.is_trained or model_name not in self.models: return None
        X = self.scaler.transform(X_batch)
        preds_enc = self.models[model_name].predict(X).astype(int)
        return self.label_encoder.inverse_transform(preds_enc).astype(int)
