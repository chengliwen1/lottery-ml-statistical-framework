"""蒙特卡洛模拟"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
import random

class MonteCarloSimulator:
    @staticmethod
    def simulate_p3(strategy_func, df, n_simulations=1000, initial_capital=10000, bet_per_round=2, n_rounds=500):
        print(f"\n[蒙特卡洛] 排列3策略模拟 ({n_simulations}次, {n_rounds}轮)...")
        capital_curves = []
        bankruptcy_count = 0
        for sim in range(n_simulations):
            capital = initial_capital
            curve = [capital]
            for round_idx in range(n_rounds):
                if capital < bet_per_round:
                    bankruptcy_count += 1
                    break
                random_idx = random.randint(0, len(df) - 1)
                actual = (int(df.iloc[random_idx]['bai']), int(df.iloc[random_idx]['shi']), int(df.iloc[random_idx]['ge']))
                predicted = strategy_func(df)
                capital -= bet_per_round
                if predicted == actual:
                    capital += 1040
                curve.append(capital)
            capital_curves.append(curve)
        final_capitals = [c[-1] for c in capital_curves if len(c) > 0]
        print(f"\n  初始资金: {initial_capital}元")
        print(f"  破产率: {bankruptcy_count/n_simulations*100:.1f}%")
        print(f"  平均最终资金: {np.mean(final_capitals):.2f}元")
        print(f"  中位数最终资金: {np.median(final_capitals):.2f}元")
        print(f"  盈利概率: {np.mean(np.array(final_capitals) > initial_capital)*100:.1f}%")
        return capital_curves, final_capitals

    @staticmethod
    def plot_curves(capital_curves, strategy_name, save_path='monte_carlo.png'):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'蒙特卡洛模拟: {strategy_name}', fontsize=14, fontweight='bold')
        ax1 = axes[0]
        n_plot = min(100, len(capital_curves))
        for i in range(n_plot):
            curve = capital_curves[i]
            ax1.plot(range(len(curve)), curve, alpha=0.3, color='steelblue', linewidth=0.5)
        max_len = max(len(c) for c in capital_curves)
        median_curve = []
        for t in range(max_len):
            values_at_t = [c[t] if t < len(c) else c[-1] for c in capital_curves]
            median_curve.append(np.median(values_at_t))
        ax1.plot(range(len(median_curve)), median_curve, color='red', linewidth=2, label='中位数')
        ax1.axhline(10000, color='black', linestyle='--', alpha=0.5, label='初始资金')
        ax1.set_xlabel('轮数'); ax1.set_ylabel('资金(元)'); ax1.set_title('资金曲线分布')
        ax1.legend(); ax1.grid(True, alpha=0.3)
        ax2 = axes[1]
        final_capitals = [c[-1] for c in capital_curves if len(c) > 0]
        ax2.hist(final_capitals, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax2.axvline(10000, color='red', linestyle='--', linewidth=2, label='初始资金')
        ax2.axvline(np.median(final_capitals), color='green', linestyle='-', linewidth=2, label=f'中位数={np.median(final_capitals):.0f}')
        ax2.set_xlabel('最终资金(元)'); ax2.set_ylabel('频数'); ax2.set_title('最终资金分布')
        ax2.legend(); ax2.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[绘图] 已保存: {save_path}")
