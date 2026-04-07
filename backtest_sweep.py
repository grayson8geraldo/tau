"""
Parameter sweep for bounce indicator on XAUUSD M15 2020-2024.
Varies: tier (1/2/3), RR (SL = TP_dist * RR), MTF trend (chart EMA200 vs H1 EMA200).
"""
import pandas as pd, numpy as np
from itertools import product

df = pd.read_csv("XAUUSD_M15_2020_2024.csv", parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
df = df[["Open","High","Low","Close"]].astype(float)

# chart EMA200
df["ema_chart"] = df["Close"].ewm(span=200, adjust=False).mean()
# H1 EMA200
h1_close = df["Close"].resample("1h").last().dropna()
h1_ema = h1_close.ewm(span=200, adjust=False).mean()
df["ema_h1"] = h1_ema.reindex(h1_ema.index.union(df.index)).ffill().reindex(df.index)

basis = df["Close"].rolling(20).mean()
dev   = df["Close"].rolling(20).std(ddof=0)
mults = {1:1.5, 2:2.5, 3:3.5}
for k,m in mults.items():
    df[f"u{k}"] = basis + dev*m
    df[f"l{k}"] = basis - dev*m

def htf_pools(rule, look=20):
    h = df["High"].resample(rule).max().dropna()
    l = df["Low"].resample(rule).min().dropna()
    hh = h.rolling(look, min_periods=5).max().shift(1)
    ll = l.rolling(look, min_periods=5).min().shift(1)
    out = pd.DataFrame({"hh":hh,"ll":ll})
    return out.reindex(out.index.union(df.index)).ffill().reindex(df.index)

d1 = htf_pools("1D"); h4 = htf_pools("4h")
df["d_hh"], df["d_ll"] = d1["hh"], d1["ll"]
df["h_hh"], df["h_ll"] = h4["hh"], h4["ll"]

def run(tier, rr, trend_col):
    u, l = df[f"u{tier}"], df[f"l{tier}"]
    ema = df[trend_col]
    buy  = (df["Close"] > ema) & (df["Low"]  < l) & (df["Low"].shift(1)  >= l.shift(1))
    sell = (df["Close"] < ema) & (df["High"] > u) & (df["High"].shift(1) <= u.shift(1))

    H = df["High"].values; L = df["Low"].values; C = df["Close"].values
    DH = df["d_hh"].values; DL = df["d_ll"].values
    HH = df["h_hh"].values; HL = df["h_ll"].values
    BUY = buy.values; SELL = sell.values
    n = len(df)

    in_pos = None
    wins=losses=0; pnl=0.0; gp=0.0; gl=0.0; eq=0.0; peak=0.0; dd=0.0

    for i in range(n):
        if in_pos is not None:
            side, entry, sl, tp = in_pos
            if side==1:
                if L[i] <= sl:
                    p = sl-entry; pnl+=p; eq+=p; gl+=-p; losses+=1; in_pos=None
                elif H[i] >= tp:
                    p = tp-entry; pnl+=p; eq+=p; gp+=p; wins+=1; in_pos=None
            else:
                if H[i] >= sl:
                    p = entry-sl; pnl+=p; eq+=p; gl+=-p; losses+=1; in_pos=None
                elif L[i] <= tp:
                    p = entry-tp; pnl+=p; eq+=p; gp+=p; wins+=1; in_pos=None
            peak = max(peak,eq); dd = min(dd, eq-peak)
        if in_pos is not None: continue
        price = C[i]
        if BUY[i]:
            cands = [x for x in (DH[i], HH[i]) if not np.isnan(x) and x>price]
            if cands:
                tp = min(cands, key=lambda x: x-price)
                sl = price - (tp-price)*rr
                in_pos = (1, price, sl, tp)
        elif SELL[i]:
            cands = [x for x in (DL[i], HL[i]) if not np.isnan(x) and x<price]
            if cands:
                tp = max(cands, key=lambda x: price-x)
                sl = price + (price-tp)*rr
                in_pos = (-1, price, sl, tp)

    n_tr = wins+losses
    if n_tr==0: return None
    pf = gp/gl if gl>0 else float("inf")
    return dict(trades=n_tr, win=round(wins/n_tr*100,1), PF=round(pf,2),
                net=round(pnl,1), maxDD=round(dd,1))

rows=[]
for tier, rr, tcol in product([1,2,3], [0.3,0.5,0.7,1.0,1.5], ["ema_chart","ema_h1"]):
    r = run(tier, rr, tcol)
    if r: rows.append({"tier":tier,"RR":rr,"trend":tcol.replace("ema_",""), **r})

res = pd.DataFrame(rows).sort_values("PF", ascending=False)
print(res.to_string(index=False))
print("\nTop 5 by net:")
print(res.sort_values("net", ascending=False).head().to_string(index=False))
