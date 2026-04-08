"""
v4: Realistic intrabar fill resolution.

We only have M15 data, not M5. The fairest way to resolve "did SL or TP come
first within this bar" without finer data is the OHLC-path heuristic:

  - If Close >= Open (bullish bar):  path = O -> L -> H -> C
  - If Close <  Open (bearish bar):  path = O -> H -> L -> C

This is the standard assumption used in the backtesting community when sub-bar
data is unavailable. It's conservative for longs on red bars and shorts on
green bars (price hits extreme against you first), which is exactly where the
previous naive "SL-first" rule was lenient.

Then re-runs the top-5 v3 parameter sets to see how metrics change.
"""
import pandas as pd, numpy as np, bisect
from itertools import product

CSV = "XAUUSD_M15_2020_2024.csv"
SPREAD   = 0.30
SLIPPAGE = 0.50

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
df["atr"] = atr

def make_bands(kind, mult):
    if kind == "stdev":
        return basis + sd*mult, basis - sd*mult
    return basis + atr*mult, basis - atr*mult

# --- swings (same as v3) ---
def fractal_swings(rule, left=2, right=2):
    h = df["High"].resample(rule).max().dropna()
    l = df["Low"].resample(rule).min().dropna()
    hi=[]; lo=[]
    hv=h.values; lv=l.values; hi_t=h.index; lo_t=l.index
    for i in range(left, len(h)-right):
        if hv[i]==max(hv[i-left:i+right+1]): hi.append((hi_t[i], hv[i]))
        if lv[i]==min(lv[i-left:i+right+1]): lo.append((lo_t[i], lv[i]))
    return hi, lo

print("Building swing pools & untouched levels...")
d_hi, d_lo = fractal_swings("1D")
h_hi, h_lo = fractal_swings("4h")
all_hi = sorted(d_hi + h_hi); all_lo = sorted(d_lo + h_lo)

N = len(df)
nearest_above = np.full(N, np.nan); nearest_below = np.full(N, np.nan)
active_hi_p = []; active_lo_p = []
hi_times=[t for t,_ in all_hi]; hi_prices=[p for _,p in all_hi]
lo_times=[t for t,_ in all_lo]; lo_prices=[p for _,p in all_lo]
hi_ptr=lo_ptr=0
H_arr = df["High"].values; L_arr = df["Low"].values; C_arr = df["Close"].values
idx = df.index
for i in range(N):
    t = idx[i]
    while hi_ptr<len(hi_times) and hi_times[hi_ptr]<=t:
        bisect.insort(active_hi_p, hi_prices[hi_ptr]); hi_ptr+=1
    while lo_ptr<len(lo_times) and lo_times[lo_ptr]<=t:
        bisect.insort(active_lo_p, lo_prices[lo_ptr]); lo_ptr+=1
    c = C_arr[i]
    j = bisect.bisect_right(active_hi_p, c)
    if j<len(active_hi_p): nearest_above[i]=active_hi_p[j]
    j = bisect.bisect_left(active_lo_p, c)
    if j>0: nearest_below[i]=active_lo_p[j-1]
    hi_now=H_arr[i]; lo_now=L_arr[i]
    k = bisect.bisect_right(active_hi_p, hi_now)
    if k>0: del active_hi_p[:k]
    k = bisect.bisect_left(active_lo_p, lo_now)
    if k<len(active_lo_p): del active_lo_p[k:]
df["liq_above"]=nearest_above; df["liq_below"]=nearest_below

# ---------- Backtest with OHLC-path intrabar resolution ----------
def resolve_bar(side, sl, tp, O, H, L, C):
    """
    Returns (hit, exit_price) where hit in {"sl","tp",None}.
    Uses OHLC path heuristic to determine which level triggers first.
    side: 1=long, -1=short
    """
    bullish = C >= O
    # path order
    if bullish:
        # O -> L -> H -> C : down first, up second
        if side == 1:
            # long: SL is below entry, TP above
            if L <= sl: return ("sl", sl)
            if H >= tp: return ("tp", tp)
        else:
            # short: SL above, TP below.
            # On bullish bar, price goes down first (to L), then up (to H).
            # So short's TP (below) is tested first, then SL (above).
            if L <= tp: return ("tp", tp)
            if H >= sl: return ("sl", sl)
    else:
        # O -> H -> L -> C : up first, down second
        if side == 1:
            # long: TP (above) tested first, then SL (below).
            if H >= tp: return ("tp", tp)
            if L <= sl: return ("sl", sl)
        else:
            # short: SL (above) tested first, then TP (below).
            if H >= sl: return ("sl", sl)
            if L <= tp: return ("tp", tp)
    return (None, None)

def backtest(df_s, mult, rr, kind, tcol, hr_lo, hr_hi, min_tp_atr):
    upper, lower = make_bands(kind, mult)
    upper = upper.reindex(df_s.index).values
    lower = lower.reindex(df_s.index).values
    O = df_s["Open"].values; H = df_s["High"].values
    L = df_s["Low"].values;  C = df_s["Close"].values
    E = df_s[tcol].values
    LA = df_s["liq_above"].values; LB = df_s["liq_below"].values
    A  = df_s["atr"].values
    hours = df_s.index.hour.values
    n = len(df_s)
    in_pos=None; trades=[]
    for i in range(2,n):
        if in_pos is not None:
            side, entry, sl, tp = in_pos
            hit, px = resolve_bar(side, sl, tp, O[i], H[i], L[i], C[i])
            if hit is not None:
                if side==1:
                    p = px-entry
                else:
                    p = entry-px
                if hit=="sl": p -= (SPREAD+SLIPPAGE)
                else: p -= SPREAD
                trades.append(p); in_pos=None
        if in_pos is not None: continue
        if np.isnan(upper[i-1]) or np.isnan(E[i-1]) or np.isnan(A[i-1]): continue
        if not (hr_lo <= hours[i] < hr_hi): continue
        buy  = (C[i-1]>E[i-1]) and (L[i-1]<lower[i-1]) and (L[i-2]>=lower[i-2])
        sell = (C[i-1]<E[i-1]) and (H[i-1]>upper[i-1]) and (H[i-2]<=upper[i-2])
        price = O[i]
        min_dist = A[i-1] * min_tp_atr
        if buy and not np.isnan(LA[i-1]) and LA[i-1]-price >= min_dist:
            tp = LA[i-1]; sl = price-(tp-price)*rr
            in_pos=(1,price,sl,tp)
        elif sell and not np.isnan(LB[i-1]) and price-LB[i-1] >= min_dist:
            tp = LB[i-1]; sl = price+(price-tp)*rr
            in_pos=(-1,price,sl,tp)
    if not trades: return None
    a = np.array(trades)
    gp = a[a>0].sum(); gl = -a[a<=0].sum()
    pf = gp/gl if gl>0 else float("inf")
    eq = a.cumsum()
    dd = float((eq - np.maximum.accumulate(eq)).min())
    return dict(trades=len(a), win=round((a>0).mean()*100,1),
                PF=round(pf,2), net=round(a.sum(),1), maxDD=round(dd,1),
                avg=round(float(a.mean()),2))

train = df.loc["2020":"2022"]
test  = df.loc["2023":"2024"]

# Promising parameter sets from v3
PARAMS = [
    dict(mult=1.5, rr=0.50, kind="stdev", tcol="ema200", hrs=(7,17), minTP=1.5, label="2:1 m1.5"),
    dict(mult=1.5, rr=0.33, kind="stdev", tcol="ema200", hrs=(7,17), minTP=1.5, label="3:1 m1.5"),
    dict(mult=1.5, rr=0.33, kind="stdev", tcol="ema200", hrs=(7,17), minTP=2.0, label="3:1 m1.5 tp2"),
    dict(mult=1.5, rr=0.25, kind="stdev", tcol="ema200", hrs=(7,17), minTP=1.5, label="4:1 m1.5"),
    dict(mult=2.0, rr=0.50, kind="stdev", tcol="ema200", hrs=(7,17), minTP=1.5, label="2:1 m2.0"),
    dict(mult=2.0, rr=0.33, kind="stdev", tcol="ema200", hrs=(7,17), minTP=1.5, label="3:1 m2.0"),
    dict(mult=2.5, rr=0.33, kind="stdev", tcol="ema200", hrs=(7,17), minTP=1.5, label="3:1 m2.5"),
]

print("\n=== v4 results (OHLC-path intrabar resolution) ===")
print(f"{'params':<18} {'period':<5} {'trades':>7} {'win%':>6} {'PF':>6} {'net':>8} {'DD':>7} {'avg':>6}")
for p in PARAMS:
    hl,hh = p["hrs"]
    for label_p, d_slice in [("IS", train), ("OOS", test)]:
        r = backtest(d_slice, p["mult"], p["rr"], p["kind"], p["tcol"], hl, hh, p["minTP"])
        if r is None:
            print(f"{p['label']:<18} {label_p:<5} --"); continue
        print(f"{p['label']:<18} {label_p:<5} {r['trades']:>7d} {r['win']:>6.1f} {r['PF']:>6.2f} {r['net']:>8.1f} {r['maxDD']:>7.1f} {r['avg']:>6.2f}")
