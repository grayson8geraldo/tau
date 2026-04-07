"""
Improved bounce backtest for XAUUSD M15 2020-2024.

Improvements:
  1. Time-of-day filter (London/NY)
  2. Untouched-swing liquidity from D1+H4 fractals (pre-computed once)
  3. ATR bands option vs stdev bands
  4. Spread cost, entry at next bar open, intrabar SL-first conservative
  5. Walk-forward: train 2020-22, test 2023-24
"""
import pandas as pd, numpy as np
from itertools import product

CSV = "XAUUSD_M15_2020_2024.csv"
SPREAD = 0.30

df = pd.read_csv(CSV, parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
df = df[["Open","High","Low","Close"]].astype(float)

df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()
h1c = df["Close"].resample("1h").last().dropna()
h1e = h1c.ewm(span=200, adjust=False).mean()
df["ema_h1"] = h1e.reindex(h1e.index.union(df.index)).ffill().reindex(df.index)

basis = df["Close"].rolling(20).mean()
sd    = df["Close"].rolling(20).std(ddof=0)
tr = pd.concat([(df["High"]-df["Low"]),
                (df["High"]-df["Close"].shift()).abs(),
                (df["Low"]-df["Close"].shift()).abs()], axis=1).max(axis=1)
atr = tr.rolling(14).mean()

def make_bands(kind, mult):
    if kind == "stdev":
        return basis + sd*mult, basis - sd*mult
    else:
        return basis + atr*mult, basis - atr*mult

# ---------- Pre-compute untouched swings as time series ----------
# Build fractal swings on D1 and H4, then for each M15 bar compute the
# nearest still-untouched swing high above close and swing low below close.
def fractal_swings(rule, left=2, right=2):
    h = df["High"].resample(rule).max().dropna()
    l = df["Low"].resample(rule).min().dropna()
    hi=[]; lo=[]
    hv=h.values; lv=l.values; hi_t=h.index; lo_t=l.index
    for i in range(left, len(h)-right):
        if hv[i]==max(hv[i-left:i+right+1]):
            hi.append((hi_t[i], hv[i]))
        if lv[i]==min(lv[i-left:i+right+1]):
            lo.append((lo_t[i], lv[i]))
    return hi, lo

print("Building swing pools...")
d_hi, d_lo = fractal_swings("1D")
h_hi, h_lo = fractal_swings("4h")
all_hi = sorted(d_hi + h_hi)
all_lo = sorted(d_lo + h_lo)
print(f"  Highs: {len(all_hi)}  Lows: {len(all_lo)}")

# For each M15 bar, find nearest untouched swing high above and low below
# A swing is "born" at its timestamp (right-edge confirmation approximated).
# It is "killed" when any subsequent bar's high >= swing_high (for highs)
# or low <= swing_low (for lows). Compute these levels per bar.
print("Computing untouched levels per bar...")
N = len(df)
H_arr = df["High"].values
L_arr = df["Low"].values
nearest_above = np.full(N, np.nan)
nearest_below = np.full(N, np.nan)

# Active swing list as sorted prices; remove on touch
import bisect
active_hi_p = []  # sorted ascending
active_hi_t = []  # parallel timestamps for cleanup if needed
active_lo_p = []

hi_ptr = 0; lo_ptr = 0
hi_times = [t for t,_ in all_hi]
hi_prices= [p for _,p in all_hi]
lo_times = [t for t,_ in all_lo]
lo_prices= [p for _,p in all_lo]

idx = df.index
for i in range(N):
    t = idx[i]
    # add new born swings whose time <= t
    while hi_ptr < len(hi_times) and hi_times[hi_ptr] <= t:
        bisect.insort(active_hi_p, hi_prices[hi_ptr])
        hi_ptr += 1
    while lo_ptr < len(lo_times) and lo_times[lo_ptr] <= t:
        bisect.insort(active_lo_p, lo_prices[lo_ptr])
        lo_ptr += 1
    # nearest above current close
    c = df["Close"].values[i]
    j = bisect.bisect_right(active_hi_p, c)
    if j < len(active_hi_p):
        nearest_above[i] = active_hi_p[j]
    j = bisect.bisect_left(active_lo_p, c)
    if j > 0:
        nearest_below[i] = active_lo_p[j-1]
    # remove swept after THIS bar (touched)
    hi_now = H_arr[i]; lo_now = L_arr[i]
    # remove all hi <= hi_now
    k = bisect.bisect_right(active_hi_p, hi_now)
    if k>0: del active_hi_p[:k]
    # remove all lo >= lo_now
    k = bisect.bisect_left(active_lo_p, lo_now)
    if k < len(active_lo_p): del active_lo_p[k:]

df["liq_above"] = nearest_above
df["liq_below"] = nearest_below
print(f"  bars with liq_above: {(~np.isnan(nearest_above)).sum()}/{N}")
print(f"  bars with liq_below: {(~np.isnan(nearest_below)).sum()}/{N}")

# ---------- Backtest ----------
def backtest(df_s, mult, rr, kind, tcol, hr_lo, hr_hi):
    upper, lower = make_bands(kind, mult)
    upper = upper.reindex(df_s.index).values
    lower = lower.reindex(df_s.index).values
    H = df_s["High"].values; L = df_s["Low"].values
    C = df_s["Close"].values; O = df_s["Open"].values
    E = df_s[tcol].values
    LA = df_s["liq_above"].values; LB = df_s["liq_below"].values
    hours = df_s.index.hour.values
    n = len(df_s)
    in_pos=None; trades=[]
    for i in range(2,n):
        if in_pos is not None:
            side, entry, sl, tp = in_pos
            if side==1:
                if L[i]<=sl: trades.append(sl-entry-SPREAD); in_pos=None
                elif H[i]>=tp: trades.append(tp-entry-SPREAD); in_pos=None
            else:
                if H[i]>=sl: trades.append(entry-sl-SPREAD); in_pos=None
                elif L[i]<=tp: trades.append(entry-tp-SPREAD); in_pos=None
        if in_pos is not None: continue
        if np.isnan(upper[i-1]) or np.isnan(E[i-1]): continue
        if not (hr_lo <= hours[i] < hr_hi): continue
        buy  = (C[i-1]>E[i-1]) and (L[i-1]<lower[i-1]) and (L[i-2]>=lower[i-2])
        sell = (C[i-1]<E[i-1]) and (H[i-1]>upper[i-1]) and (H[i-2]<=upper[i-2])
        price = O[i]
        if buy and not np.isnan(LA[i-1]) and LA[i-1]>price:
            tp = LA[i-1]; sl = price-(tp-price)*rr
            in_pos=(1,price,sl,tp)
        elif sell and not np.isnan(LB[i-1]) and LB[i-1]<price:
            tp = LB[i-1]; sl = price+(price-tp)*rr
            in_pos=(-1,price,sl,tp)
    if not trades: return None
    a = np.array(trades)
    gp = a[a>0].sum(); gl = -a[a<=0].sum()
    pf = gp/gl if gl>0 else float("inf")
    eq = a.cumsum()
    dd = float((eq - np.maximum.accumulate(eq)).min())
    return dict(trades=len(a), win=round((a>0).mean()*100,1),
                PF=round(pf,2), net=round(a.sum(),1), maxDD=round(dd,1))

train = df.loc["2020":"2022"]
test  = df.loc["2023":"2024"]
print(f"Train {len(train)}  Test {len(test)}")

print("\n=== IN-SAMPLE 2020-2022 ===")
rows=[]
grid = list(product(
    [1.5, 2.0, 2.5, 3.0],
    [0.3, 0.5, 0.7, 1.0],
    ["stdev","atr"],
    ["ema200","ema_h1"],
    [(7,17),(12,17),(0,24)],
))
for mult,rr,kind,tcol,(hl,hh) in grid:
    r = backtest(train, mult, rr, kind, tcol, hl, hh)
    if r and r["trades"]>=50:
        rows.append({"mult":mult,"RR":rr,"band":kind,"trend":tcol,"hrs":f"{hl}-{hh}", **r})

res = pd.DataFrame(rows).sort_values("PF", ascending=False)
print(res.head(15).to_string(index=False))

if not res.empty:
    print("\n=== TOP-5 IS -> OOS 2023-2024 ===")
    for _, row in res.head(5).iterrows():
        hl,hh = map(int,row["hrs"].split("-"))
        oos = backtest(test, row["mult"], row["RR"], row["band"], row["trend"], hl, hh)
        print(f"  IS PF={row['PF']:.2f} net={row['net']:>7.1f} trades={row['trades']:>4d} | "
              f"OOS {oos}")
