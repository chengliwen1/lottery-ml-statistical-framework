"""信息论分析工具"""
import numpy as np
from math import log2
from collections import defaultdict

class InformationTheory:
    @staticmethod
    def shannon_entropy(sequence, base=2):
        _, counts = np.unique(sequence, return_counts=True)
        probs = counts / len(sequence)
        return -np.sum(probs * np.log(probs + 1e-10)) / np.log(base)

    @staticmethod
    def max_entropy(n_symbols):
        return log2(n_symbols)

    @staticmethod
    def entropy_rate(sequence, k_max=5):
        n = len(sequence)
        entropy_rates = {}
        for k in range(1, k_max + 1):
            if n <= k + 1: break
            joint_counts = defaultdict(int)
            conditional_counts = defaultdict(lambda: defaultdict(int))
            for i in range(k, n):
                history = tuple(sequence[i-k:i])
                current = sequence[i]
                joint_counts[(history, current)] += 1
                conditional_counts[history][current] += 1
            conditional_entropy = 0
            total = sum(joint_counts.values())
            for history, current_counts in conditional_counts.items():
                history_count = sum(current_counts.values())
                history_prob = history_count / total
                local_entropy = 0
                for count in current_counts.values():
                    p = count / history_count
                    local_entropy -= p * log2(p + 1e-10)
                conditional_entropy += history_prob * local_entropy
            entropy_rates[k] = conditional_entropy
        return entropy_rates

    @staticmethod
    def mutual_information(x, y, bins=10):
        x_discrete = np.digitize(x, np.histogram(x, bins=bins)[1])
        y_discrete = np.digitize(y, np.histogram(y, bins=bins)[1])
        joint_counts = defaultdict(int)
        x_counts = defaultdict(int)
        y_counts = defaultdict(int)
        for xi, yi in zip(x_discrete, y_discrete):
            joint_counts[(xi, yi)] += 1
            x_counts[xi] += 1
            y_counts[yi] += 1
        n = len(x)
        mi = 0
        for (xi, yi), count in joint_counts.items():
            p_xy = count / n
            p_x = x_counts[xi] / n
            p_y = y_counts[yi] / n
            mi += p_xy * log2((p_xy + 1e-10) / (p_x * p_y + 1e-10))
        return mi

    @staticmethod
    def analyze_lottery(df, lottery_type='p3'):
        print("\n" + "=" * 70)
        print("【信息论分析】量化彩票数据的不可预测性")
        print("=" * 70)
        positions = ['bai', 'shi', 'ge'] if lottery_type == 'p3' else ['blue']
        n_symbols = 10 if lottery_type == 'p3' else 16
        for pos in positions:
            series = df[pos].values.astype(int)
            print(f"\n[{pos}位] 信息论指标:")
            print("-" * 50)
            h = InformationTheory.shannon_entropy(series)
            h_max = InformationTheory.max_entropy(n_symbols)
            redundancy = 1 - h / h_max
            print(f"  香农熵 H(X) = {h:.4f} bits")
            print(f"  最大熵 H_max = {h_max:.4f} bits")
            print(f"  冗余度 = {redundancy*100:.2f}% (越接近0越随机)")
            er = InformationTheory.entropy_rate(series, k_max=5)
            print(f"  熵率分析:")
            for k, rate in er.items():
                reduction = (h - rate) / h * 100 if h > 0 else 0
                print(f"    k={k}: H(X_k|...) = {rate:.4f} bits (下降{reduction:.2f}%)")
            random_series = np.random.randint(0, n_symbols, len(series))
            h_random = InformationTheory.shannon_entropy(random_series)
            print(f"  对比: 纯随机序列熵 = {h_random:.4f} bits")
            print(f"  结论: {'✓ 接近随机' if abs(h - h_random) < 0.1 else '✗ 偏离随机'}")
            if lottery_type == 'p3' and pos == 'bai':
                mi_bs = InformationTheory.mutual_information(df['bai'].values, df['shi'].values)
                mi_bg = InformationTheory.mutual_information(df['bai'].values, df['ge'].values)
                mi_sg = InformationTheory.mutual_information(df['shi'].values, df['ge'].values)
                print(f"\n  跨位置互信息:")
                print(f"    I(百位;十位) = {mi_bs:.4f} bits")
                print(f"    I(百位;个位) = {mi_bg:.4f} bits")
                print(f"    I(十位;个位) = {mi_sg:.4f} bits")
        print("=" * 70)
