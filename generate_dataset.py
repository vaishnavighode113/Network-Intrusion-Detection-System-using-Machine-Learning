"""
generate_dataset.py
Generates a realistic NSL-KDD style dataset for the
Network Intrusion Detection System project.
Run this FIRST before anything else.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

N = 25000  # total records

# ── helpers ──────────────────────────────────────────────
def rand_choice(options, size, weights=None):
    return np.random.choice(options, size=size, p=weights)

# ── label distribution ────────────────────────────────────
labels      = ['normal', 'DoS', 'Probe', 'R2L', 'U2R']
label_dist  = [0.55, 0.22, 0.12, 0.08, 0.03]
label_col   = rand_choice(labels, N, label_dist)

# ── protocol / service / flag ─────────────────────────────
protocol_map = {
    'normal': rand_choice(['tcp','udp','icmp'], N, [0.7,0.2,0.1]),
    'DoS':    rand_choice(['tcp','icmp','udp'], N, [0.5,0.4,0.1]),
    'Probe':  rand_choice(['tcp','udp','icmp'], N, [0.4,0.3,0.3]),
    'R2L':    rand_choice(['tcp','udp'],        N, [0.8,0.2]),
    'U2R':    rand_choice(['tcp'],              N),
}

services = ['http','ftp','ssh','smtp','dns','telnet','pop3','imap','https','other']
flags    = ['SF','S0','REJ','RSTO','SH','S1','S2','S3','OTH']

rows = []
for i in range(N):
    lbl = label_col[i]

    if lbl == 'normal':
        duration     = np.random.exponential(5)
        src_bytes    = np.random.randint(100, 5000)
        dst_bytes    = np.random.randint(100, 8000)
        wrong_frag   = 0
        hot          = np.random.randint(0, 5)
        num_failed   = 0
        logged_in    = 1
        count        = np.random.randint(1, 20)
        srv_count    = np.random.randint(1, 20)
        serror_rate  = round(np.random.uniform(0, 0.1), 2)
        rerror_rate  = round(np.random.uniform(0, 0.1), 2)
        flag         = 'SF'
        service      = rand_choice(services[:5], 1)[0]

    elif lbl == 'DoS':
        duration     = np.random.exponential(0.5)
        src_bytes    = np.random.randint(0, 500)
        dst_bytes    = np.random.randint(0, 100)
        wrong_frag   = np.random.randint(0, 3)
        hot          = 0
        num_failed   = np.random.randint(0, 5)
        logged_in    = 0
        count        = np.random.randint(200, 512)
        srv_count    = np.random.randint(200, 512)
        serror_rate  = round(np.random.uniform(0.7, 1.0), 2)
        rerror_rate  = round(np.random.uniform(0.0, 0.3), 2)
        flag         = rand_choice(['S0','S1','REJ'], 1)[0]
        service      = rand_choice(['http','smtp','ftp'], 1)[0]

    elif lbl == 'Probe':
        duration     = np.random.exponential(2)
        src_bytes    = np.random.randint(0, 1000)
        dst_bytes    = np.random.randint(0, 500)
        wrong_frag   = 0
        hot          = np.random.randint(0, 3)
        num_failed   = np.random.randint(0, 10)
        logged_in    = 0
        count        = np.random.randint(100, 512)
        srv_count    = np.random.randint(1, 50)
        serror_rate  = round(np.random.uniform(0.0, 0.5), 2)
        rerror_rate  = round(np.random.uniform(0.0, 0.5), 2)
        flag         = rand_choice(['S0','REJ','SF'], 1)[0]
        service      = rand_choice(services, 1)[0]

    elif lbl == 'R2L':
        duration     = np.random.exponential(10)
        src_bytes    = np.random.randint(100, 3000)
        dst_bytes    = np.random.randint(100, 2000)
        wrong_frag   = 0
        hot          = np.random.randint(0, 10)
        num_failed   = np.random.randint(5, 30)
        logged_in    = 0
        count        = np.random.randint(1, 50)
        srv_count    = np.random.randint(1, 50)
        serror_rate  = round(np.random.uniform(0.0, 0.2), 2)
        rerror_rate  = round(np.random.uniform(0.0, 0.2), 2)
        flag         = rand_choice(['SF','REJ'], 1)[0]
        service      = rand_choice(['ftp','telnet','ssh','smtp'], 1)[0]

    else:  # U2R
        duration     = np.random.exponential(15)
        src_bytes    = np.random.randint(200, 4000)
        dst_bytes    = np.random.randint(200, 4000)
        wrong_frag   = 0
        hot          = np.random.randint(10, 30)
        num_failed   = np.random.randint(0, 5)
        logged_in    = 1
        count        = np.random.randint(1, 10)
        srv_count    = np.random.randint(1, 10)
        serror_rate  = round(np.random.uniform(0.0, 0.1), 2)
        rerror_rate  = round(np.random.uniform(0.0, 0.1), 2)
        flag         = 'SF'
        service      = rand_choice(['ssh','telnet','ftp'], 1)[0]

    rows.append({
        'duration':         round(duration, 2),
        'protocol_type':    protocol_map[lbl][i],
        'service':          service,
        'flag':             flag,
        'src_bytes':        src_bytes,
        'dst_bytes':        dst_bytes,
        'wrong_fragment':   wrong_frag,
        'hot':              hot,
        'num_failed_logins':num_failed,
        'logged_in':        logged_in,
        'count':            count,
        'srv_count':        srv_count,
        'serror_rate':      serror_rate,
        'rerror_rate':      rerror_rate,
        'label':            lbl,
    })

df = pd.DataFrame(rows)

os.makedirs('data', exist_ok=True)
train = df.sample(frac=0.8, random_state=42)
test  = df.drop(train.index)

train.to_csv('data/train.csv', index=False)
test.to_csv('data/test.csv',   index=False)

print(f"✅ Dataset generated!")
print(f"   Train: {len(train)} records")
print(f"   Test : {len(test)}  records")
print(f"\nLabel distribution (train):")
print(train['label'].value_counts())
