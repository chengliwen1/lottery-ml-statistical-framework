"""数据获取工具"""
import requests
import os
import pandas as pd

CSV_SSQ = 'ssq_data.csv'
CSV_P3 = 'pl3_data.csv'
URL_SSQ = 'http://e.17500.cn/getData/ssq.TXT'
URL_P3 = 'http://e.17500.cn/getData/pl3.TXT'
HEADERS = {'User-Agent': 'Mozilla/5.0'}

def fetch(url, name):
    try:
        print(f"[网络] 获取{name}...")
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        return r.text
    except Exception as e:
        print(f"[网络] {name}失败: {e}")
        return None

def load_csv(path, name):
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, encoding='utf-8')
        print(f"[本地] {name}: {path} ({len(df)}期)")
        return df
    except:
        return None

def save_csv(df, path, name):
    try:
        df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"[本地] {name}已保存")
    except:
        pass

def parse_ssq(text):
    data = []
    for line in text.strip().splitlines():
        p = line.split()
        if len(p) >= 9:
            data.append([p[0], p[1]] + p[2:9])
    df = pd.DataFrame(data, columns=['issue','date','red1','red2','red3','red4','red5','red6','blue'])
    for c in ['red1','red2','red3','red4','red5','red6','blue']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna().sort_values('issue').reset_index(drop=True)

def parse_p3(text):
    data = []
    for line in text.strip().splitlines():
        p = line.split()
        if len(p) >= 5:
            data.append([p[0], p[1], p[2], p[3], p[4]])
    df = pd.DataFrame(data, columns=['issue','date','bai','shi','ge'])
    for c in ['bai','shi','ge']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna().sort_values('issue').reset_index(drop=True)

def load_or_update_ssq():
    local = load_csv(CSV_SSQ, '双色球')
    net = fetch(URL_SSQ, '双色球')
    if net:
        df = parse_ssq(net)
        if local is not None and str(df['issue'].iloc[-1]) <= str(local['issue'].iloc[-1]):
            return local
        save_csv(df, CSV_SSQ, '双色球')
        return df
    return local

def load_or_update_p3():
    local = load_csv(CSV_P3, '排列3')
    net = fetch(URL_P3, '排列3')
    if net:
        df = parse_p3(net)
        if local is not None and str(df['issue'].iloc[-1]) <= str(local['issue'].iloc[-1]):
            return local
        save_csv(df, CSV_P3, '排列3')
        return df
    return local
