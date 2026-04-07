"""
Backtest of bounce_indicator.pine logic on XAUUSD M15 2020-2024.

Faithfully ports the Pine logic:
  - Trend Ribbon: 200 EMA (chart TF, no MTF here)
  - Deviation: SMA(20) +/- stdev*mult (1.5 / 2.5 / 3.5)
  - Trend filter: longs only above EMA, shorts only below
  - Liquidity targets: nearest untouched swing high/low from D1 and H4
    using highest/lowest over last 20 bars of those TFs (matches Pine)
  - "No target -> no entry" rule enforced
  - TP = liquidity target, SL = entry +/- TP_distance * RR (RR=1.0)
  - One position at a time per tier; sequential bar-by-bar fill simulation
"""
import pandas as pd
import numpy as np

CSV = "XAUUSD_M15_2020_2024.csv"

df = pd.read_csv(CSV, parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
df = df[["Open","High","Low","Close"]].astype(float)

# --- Trend MA ---
df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()

# --- Deviation bands ---
basis = df["Close"].rolling(20).mean()
dev   = df["Close"].rolling(20).std(ddof=0)
for k, m in [(1,1.5),(2,2.5),(3,3.5)]:
    df[f"u{k}"] = basis + dev*m
    df[f"l{k}"] = basis - dev*m

# --- Higher TF swing pools (D1, H4), highest/lowest over last 20 closed bars ---
def htf_pools(df, rule, look=20):
    h = df["High"].resample(rule).max().dropna()
    l = df["Low"].resample(rule).min().dropna()
    hh = h.rolling(look, min_periods=5).max().shift(1)
    ll = l.rolling(look, min_periods=5).min().shift(1)
    out = pd.DataFrame({"hh":hh, "ll":ll})
    out = out.reindex(out.index.union(df.index)).ffill().reindex(df.index)
    return out

d1 = htf_pools(df, "1D")
h4 = htf_pools(df, "4h")
df["d_hh"], df["d_ll"] = d1["hh"], d1["ll"]
df["h_hh"], df["h_ll"] = h4["hh"], h4["ll"]

# --- Signal crosses (tier 2 only by default — рекомендация автора) ---
df["buy2"]  = (df["Close"] > df["ema200"]) & (df["Low"]  < df["l2"]) & (df["Low"].shift(1)  >= df["l2"].shift(1))
df["sell2"] = (df["Close"] < df["ema200"]) & (df["High"] > df["u2"]) & (df["High"].shift(1) <= df["u2"].shift(1))

# --- Nearest target above/below ---
def nearest(price, *levels, side):
    # side='above' picks min level > price; 'below' picks max level < price
    cands = [lv for lv in levels if not np.isnan(lv) and ((side=="above" and lv>price) or (side=="below" and lv<price))]
    if not cands: return np.nan
    return min(cands, key=lambda lv: abs(lv-price))

RR = 1.0
trades = []
in_pos = None  # dict

rows = df.itertuples()
arr = df.to_records()
n = len(df)

for i in range(n):
    r = arr[i]
    price = r.Close
    # manage open position first using this bar's H/L
    if in_pos is not None:
        hi, lo = r.High, r.Low
        if in_pos["side"] == "long":
            if lo <= in_pos["sl"]:
                trades.append({**in_pos, "exit_t": r.Timestamp, "exit": in_pos["sl"], "pnl": in_pos["sl"]-in_pos["entry"], "result":"loss"})
                in_pos = None
            elif hi >= in_pos["tp"]:
                trades.append({**in_pos, "exit_t": r.Timestamp, "exit": in_pos["tp"], "pnl": in_pos["tp"]-in_pos["entry"], "result":"win"})
                in_pos = None
        else:
            if hi >= in_pos["sl"]:
                trades.append({**in_pos, "exit_t": r.Timestamp, "exit": in_pos["sl"], "pnl": in_pos["entry"]-in_pos["sl"], "result":"loss"})
                in_pos = None
            elif lo <= in_pos["tp"]:
                trades.append({**in_pos, "exit_t": r.Timestamp, "exit": in_pos["tp"], "pnl": in_pos["entry"]-in_pos["tp"], "result":"win"})
                in_pos = None

    if in_pos is not None:
        continue
    if np.isnan(r.ema200) or np.isnan(r.u2) or np.isnan(r.d_hh):
        continue

    if r.buy2:
        tp = nearest(price, r.d_hh, r.h_hh, side="above")
        if not np.isnan(tp):
            sl = price - (tp - price) * RR
            in_pos = {"side":"long","entry_t":r.Timestamp,"entry":price,"sl":sl,"tp":tp}
    elif r.sell2:
        tp = nearest(price, r.d_ll, r.h_ll, side="below")
        if not np.isnan(tp):
            sl = price + (price - tp) * RR
            in_pos = {"side":"short","entry_t":r.Timestamp,"entry":price,"sl":sl,"tp":tp}

t = pd.DataFrame(trades)
if t.empty:
    print("No trades.")
    raise SystemExit

t["year"] = pd.to_datetime(t["entry_t"]).dt.year
def stats(g):
    wins = (g["result"]=="win").sum()
    losses = (g["result"]=="loss").sum()
    n = len(g)
    wr = wins/n*100
    pnl = g["pnl"].sum()
    avg = g["pnl"].mean()
    gp = g.loc[g["pnl"]>0,"pnl"].sum()
    gl = -g.loc[g["pnl"]<0,"pnl"].sum()
    pf = gp/gl if gl>0 else float("inf")
    eq = g["pnl"].cumsum()
    dd = (eq - eq.cummax()).min()
    return pd.Series({"trades":n,"win%":round(wr,1),"PF":round(pf,2),"net_$":round(pnl,1),"avg":round(avg,2),"maxDD":round(dd,1)})

print("=== Per-year ===")
print(t.groupby("year").apply(stats).to_string())
print("\n=== Total ===")
print(stats(t).to_string())
print(f"\nLong trades:  {(t['side']=='long').sum()}")
print(f"Short trades: {(t['side']=='short').sum()}")
