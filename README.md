# 🎲 Lottery ML Statistical Framework v3.0

> **A rigorous statistical framework for demonstrating why ML cannot predict lottery outcomes.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Build](https://img.shields.io/badge/Build-Passing-brightgreen)](https://github.com)

## 📖 Overview

This is not a "lottery prediction system." It is a **complete statistical experimental framework** designed to:

1. **Prove** that lottery data passes all randomness tests (runs test, Ljung-Box, uniformity)
2. **Prove** that ML models are not significantly better than random guessing (permutation test)
3. **Quantify** prediction uncertainty using Conformal Prediction
4. **Simulate** long-term capital curves via Monte Carlo methods
5. **Measure** information-theoretic limits (entropy rate, mutual information)

**Core Philosophy:** *"The code doesn't predict the lottery. It predicts that you cannot predict the lottery."*

## 🚀 Quick Start

### Option 1: Docker (Recommended)
```bash
docker build -t lottery-ml .
docker run -it --rm -p 8080:8080 lottery-ml
```

### Option 2: Local Python
```bash
pip install -r requirements.txt
python src/main.py
```

### Option 3: Web Interface
```bash
cd web
pip install -r requirements.txt
python app.py
# Open http://localhost:8080
```

## 📁 Project Structure

```
lottery-ml-statistical-framework/
├── src/
│   ├── main.py                    # Entry point
│   ├── models/
│   │   ├── ml_trainer.py         # ML models with permutation tests
│   │   ├── conformal.py          # Conformal prediction
│   │   └── ensemble.py           # Adaptive ensemble learning
│   ├── analysis/
│   │   ├── info_theory.py        # Shannon entropy, entropy rate, MI
│   │   ├── statistical_tests.py  # Runs test, Ljung-Box
│   │   ├── asymmetric_loss.py    # Prize-structure-aware loss
│   │   └── monte_carlo.py        # Capital curve simulation
│   └── utils/
│       ├── data_fetcher.py       # Lottery data download
│       └── feature_engineering.py # Feature construction
├── web/                           # Flask web interface
│   ├── app.py
│   ├── templates/
│   └── static/
├── android/                       # Android APK build files
│   ├── buildozer.spec
│   └── main.py                    # Kivy entry point
├── docker/
│   └── Dockerfile
├── tests/                         # Unit tests
├── docs/                          # Documentation
├── data/                          # Downloaded lottery data
├── requirements.txt
├── LICENSE
└── README.md
```

## 🔬 Key Features

### v1.0 → v2.0 → v3.0 Evolution

| Feature | v1.0 | v2.0 | v3.0 |
|---------|------|------|------|
| Permutation Test | ❌ | ✅ | ✅ |
| Randomness Tests | ❌ | ✅ | ✅ |
| Conformal Prediction | ❌ | ✅ | ✅ |
| Adaptive Ensemble | ❌ | ✅ | ✅ |
| Sharpe Ratio / Max Drawdown | ❌ | ✅ | ✅ |
| **Asymmetric Loss** | ❌ | ❌ | ✅ |
| **Monte Carlo Simulation** | ❌ | ❌ | ✅ |
| **Information Theory Analysis** | ❌ | ❌ | ✅ |

### Statistical Rigor Checklist

- [x] **Permutation Test** (200 iterations, p < 0.01 threshold)
- [x] **Wald-Wolfowitz Runs Test**
- [x] **Ljung-Box Test** (10 lags)
- [x] **Chi-square Uniformity Test**
- [x] **Shannon Entropy & Entropy Rate**
- [x] **Mutual Information** (cross-position)
- [x] **K-L Divergence** (vs uniform)
- [x] **Brier Score** (probability calibration)
- [x] **Sharpe Ratio** (risk-adjusted return)
- [x] **Maximum Drawdown**

## 📱 Android APK Build

### Prerequisites
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install -y git zip unzip openjdk-17-jdk python3-pip autoconf libtool pkg-config zlib1g-dev libncurses5-dev libssl-dev libffi-dev

pip install buildozer cython kivy
```

### Build APK
```bash
cd android
buildozer android debug
# Output: bin/*.apk
```

### Alternative: Pydroid 3 (No Build Required)
Install [Pydroid 3](https://play.google.com/store/apps/details?id=ru.iiec.pydroid3) on Android, copy `src/` folder, and run `main.py` directly.

## 🧪 Sample Output

```
[信息论分析] 排列3 - 百位
  香农熵 H(X) = 3.3198 bits
  最大熵 H_max = 3.3219 bits
  冗余度 = 0.06% → 几乎完全随机

  熵率分析:
    k=1: H(X_k|X_{k-1}) = 3.3189 bits (下降0.03%)
    k=5: H(X_k|X_{k-1}...X_0) = 3.3140 bits (下降0.17%)

  互信息 I(百位;十位) = 0.0012 bits → 独立

[置换检验] RandomForest
  真实准确率: 0.1012
  置换分布均值: 0.1001 ± 0.0034
  p值 = 0.4231 > 0.01 → ❌ 不显著

[蒙特卡洛] 纯随机策略 500轮×1000次
  破产率: 94.2%
  中位数最终资金: 0元
  盈利概率: 2.1%
```

## ⚠️ Disclaimer

> **This project is for educational and research purposes only.**
> 
> Lottery outcomes are governed by mathematical laws of probability. No machine learning model, statistical test, or "system" can overcome the fundamental randomness of properly conducted lottery draws.
> 
> **Expected return rate: ~50%. Long-term outcome: guaranteed loss.**

## 📄 License

MIT License - See [LICENSE](LICENSE)

## 🙏 Acknowledgments

- Scikit-learn for ML infrastructure
- Kivy/Buildozer for Android packaging
- The entire field of statistical inference for proving the obvious
