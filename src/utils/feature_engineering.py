"""特征工程 v2.0"""
import numpy as np
import pandas as pd
import scipy.stats

def build_p3_features(df, window=50):
    features, targets = [], {'bai': [], 'shi': [], 'ge': []}
    for i in range(window, len(df)):
        recent = df.iloc[i-window:i]
        feat = {}
        for pos in ['bai', 'shi', 'ge']:
            vals = recent[pos].values.astype(float)
            feat[f'{pos}_mean'] = np.mean(vals)
            feat[f'{pos}_std'] = np.std(vals) if np.std(vals) > 0 else 0
            feat[f'{pos}_skew'] = scipy.stats.skew(vals) if len(vals) > 2 else 0
            feat[f'{pos}_kurt'] = scipy.stats.kurtosis(vals) if len(vals) > 3 else 0
            for d in range(10):
                feat[f'{pos}_freq_{d}'] = np.sum(vals == d) / window
            feat[f'{pos}_odd'] = np.sum(vals % 2) / window
            feat[f'{pos}_big'] = np.sum(vals >= 5) / window
            if len(vals) >= 4:
                fft_vals = np.abs(np.fft.fft(vals - np.mean(vals)))
                feat[f'{pos}_fft_peak'] = np.max(fft_vals[1:len(fft_vals)//2]) if len(fft_vals) > 2 else 0
            else:
                feat[f'{pos}_fft_peak'] = 0
            for j in range(1, min(4, window+1)):
                feat[f'{pos}_lag{j}'] = df.iloc[i-j][pos]
        sums = recent['bai'].values + recent['shi'].values + recent['ge'].values
        feat['sum_mean'] = np.mean(sums)
        feat['sum_std'] = np.std(sums) if np.std(sums) > 0 else 0
        features.append(feat)
        for pos in ['bai', 'shi', 'ge']:
            targets[pos].append(int(df.iloc[i][pos]))
    return pd.DataFrame(features), {k: np.array(v) for k, v in targets.items()}

def build_ssq_features(df, window=50):
    red_cols = ['red1','red2','red3','red4','red5','red6']
    features, targets = [], []
    for i in range(window, len(df)):
        recent = df.iloc[i-window:i]
        all_reds = recent[red_cols].values.flatten().astype(float)
        blues = recent['blue'].values.astype(float)
        feat = {
            'red_mean': np.mean(all_reds), 'red_std': np.std(all_reds) if np.std(all_reds) > 0 else 0,
            'red_skew': scipy.stats.skew(all_reds) if len(all_reds) > 2 else 0,
            'blue_mean': np.mean(blues), 'blue_std': np.std(blues) if np.std(blues) > 0 else 0,
            'odd_ratio': np.sum(all_reds % 2) / len(all_reds),
            'big_ratio': np.sum(all_reds > 16) / len(all_reds),
            'sum_red': np.sum(all_reds),
        }
        for j in range(1, min(4, window+1)):
            feat[f'r1_l{j}'] = df.iloc[i-j]['red1']
            feat[f'bl_l{j}'] = df.iloc[i-j]['blue']
        for num in range(1, 34):
            feat[f'rf_{num}'] = np.sum(all_reds == num) / window
        for num in range(1, 17):
            feat[f'bf_{num}'] = np.sum(blues == num) / window
        features.append(feat)
        targets.append(int(df.iloc[i]['blue']))
    return pd.DataFrame(features), np.array(targets)
