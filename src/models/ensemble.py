"""自适应集成"""
import numpy as np
from collections import defaultdict, deque
import random

class AdaptiveEnsemble:
    def __init__(self, trainers, memory_window=50, eta=0.1):
        self.trainers = trainers
        self.memory_window = memory_window
        self.eta = eta
        self.weights = {}
        self.performance_history = {}
        self.model_names = []
        for pos, trainer in trainers.items():
            if trainer.is_trained:
                self.model_names = list(trainer.models.keys())
                self.weights[pos] = np.ones(len(self.model_names)) / len(self.model_names)
                self.performance_history[pos] = {name: deque(maxlen=memory_window) for name in self.model_names}

    def predict_ensemble(self, pos, X_latest=None):
        if pos not in self.trainers or not self.trainers[pos].is_trained:
            return random.randint(0, 9)
        ensemble_proba = defaultdict(float)
        total_weight = 0
        for idx, name in enumerate(self.model_names):
            if name in self.trainers[pos].models:
                # 简化：直接使用点预测
                pred = self.trainers[pos].predict(name, X_latest)
                if pred is not None:
                    weight = self.weights[pos][idx]
                    ensemble_proba[pred] += weight
                    total_weight += weight
        if total_weight > 0 and ensemble_proba:
            return max(ensemble_proba, key=ensemble_proba.get)
        return random.randint(0, 9)

    def update_weights(self, pos, actual, predictions):
        if pos not in self.weights: return
        losses = []
        for name in self.model_names:
            if name in predictions:
                loss = 0 if predictions[name] == actual else 1
                self.performance_history[pos][name].append(loss)
                avg_loss = np.mean(self.performance_history[pos][name]) if self.performance_history[pos][name] else 1.0
                losses.append(avg_loss)
            else:
                losses.append(1.0)
        losses = np.array(losses)
        new_weights = np.exp(-self.eta * losses)
        new_weights = new_weights / np.sum(new_weights)
        self.weights[pos] = new_weights

    def get_weight_report(self):
        return {pos: {name: f"{w:.3f}" for name, w in zip(self.model_names, self.weights[pos])} for pos in self.weights}
