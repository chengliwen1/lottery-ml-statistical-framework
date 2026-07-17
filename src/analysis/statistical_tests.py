"""统计检验工具"""
import numpy as np
import scipy.stats
from math import sqrt
from sklearn.model_selection import cross_val_score

class StatisticalTests:
    @staticmethod
    def runs_test(sequence):
        n = len(sequence)
        if n < 10: return 0, 1.0
        median = np.median(sequence)
        binary = (sequence > median).astype(int)
        runs = 1
        for i in range(1, n):
            if binary[i] != binary[i-1]: runs += 1
        n1, n2 = np.sum(binary), n - np.sum(binary)
        if n1 == 0 or n2 == 0: return 0, 1.0
        expected_runs = (2 * n1 * n2) / n + 1
        std_runs = sqrt((2 * n1 * n2 * (2 * n1 * n2 - n)) / (n**2 * (n - 1)))
        if std_runs == 0: return 0, 1.0
        z = (runs - expected_runs) / std_runs
        p_value = 2 * (1 - scipy.stats.norm.cdf(abs(z)))
        return z, p_value

    @staticmethod
    def ljung_box_test(sequence, lags=10):
        n = len(sequence)
        if n <= lags: return 0, 1.0
        autocorrs = []
        for lag in range(1, lags + 1):
            if lag < n:
                r = np.corrcoef(sequence[:-lag], sequence[lag:])[0, 1]
                if np.isnan(r): r = 0
                autocorrs.append(r)
        lb_stat = n * (n + 2) * sum([(r**2) / (n - i) for i, r in enumerate(autocorrs, 1)])
        p_value = 1 - scipy.stats.chi2.cdf(lb_stat, lags)
        return lb_stat, p_value

    @staticmethod
    def permutation_test(model_class, model_params, X, y, n_permutations=200, cv_folds=3):
        print(f"[统计检验] 置换检验 ({n_permutations}次)...")
        real_model = model_class(**model_params)
        real_scores = cross_val_score(real_model, X, y, cv=cv_folds, scoring='accuracy')
        real_score = np.mean(real_scores)
        perm_scores = []
        for i in range(n_permutations):
            y_perm = np.random.permutation(y)
            perm_model = model_class(**model_params)
            try:
                perm_score = np.mean(cross_val_score(perm_model, X, y_perm, cv=cv_folds, scoring='accuracy'))
                perm_scores.append(perm_score)
            except:
                perm_scores.append(1.0 / len(np.unique(y)))
        perm_scores = np.array(perm_scores)
        p_value = np.mean(perm_scores >= real_score)
        return real_score, perm_scores, p_value

    @staticmethod
    def test_series(series, name="序列"):
        print(f"\n[随机性检验] {name}")
        print("-" * 50)
        z, p_runs = StatisticalTests.runs_test(series)
        print(f"  游程检验: z={z:.3f}, p={p_runs:.4f} {'✓ 随机' if p_runs > 0.05 else '✗ 非随机'}")
        lb, p_lb = StatisticalTests.ljung_box_test(series)
        print(f"  Ljung-Box: stat={lb:.3f}, p={p_lb:.4f} {'✓ 无自相关' if p_lb > 0.05 else '✗ 存在自相关'}")
        unique, counts = np.unique(series, return_counts=True)
        expected = len(series) / len(unique)
        chi2 = np.sum((counts - expected)**2 / expected)
        p_uniform = 1 - scipy.stats.chi2.cdf(chi2, len(unique) - 1)
        print(f"  均匀性检验: χ²={chi2:.3f}, p={p_uniform:.4f} {'✓ 均匀' if p_uniform > 0.05 else '✗ 不均匀'}")
        is_random = (p_runs > 0.05) and (p_lb > 0.05) and (p_uniform > 0.05)
        print(f"  综合结论: {'数据通过随机性检验，ML无效' if is_random else '数据可能存在模式'}")
        return is_random
