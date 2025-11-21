import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import norm
from datetime import datetime, timedelta
from scipy.signal import find_peaks

# ===== Config =====
CONTRACT_SIZE = 100
DAYS_IN_YEAR = 252
r = 0.0
q = 0.0
STRIKE_TICK = 1  # cambia a 5 o 25 per SPX

st.set_page_config(page_title="Gamma Dashboard", layout="wide")

# ===== Black–Scholes =====
def d1(S, K, vol, T, r=0.0, q=0.0):
    return (np.log(S/K) + (r - q + 0.5*vol**2)*T) / (vol*np.sqrt(T))

def bs_gamma(S, K, vol, T, r=0.0, q=0.0):
    if T <= 0 or vol <= 0 or S <= 0:
        return 0.0
    _d1 = d1(S, K, vol, T, r, q)
    return np.exp(-q*T) * norm.pdf(_d1) / (S * vol * np.sqrt(T))

def bs_delta_call(S, K, vol, T, r=0.0, q=0.0):
    if T <= 0 or vol <= 0 or S <= 0:
        return 0.0
    _d1 = d1(S, K, vol, T, r, q)
    return np.exp(-q*T) * norm.cdf(_d1)

def bs_delta_put(S, K, vol, T, r=0.0, q=0.0):
    # put delta = call delta - e^{-qT}
    return bs_delta_call(S, K, vol, T, r, q) - np.exp(-q*T)

# ===== Parse CSV CBOE =====
def parse_cboe_csv(uploaded_file):
    raw = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    lines = raw.splitlines()
    # Spot
    spot_line = lines[1] if len(lines) > 1 else ""
    try:
        spot = float(spot_line.split(',')[1].split('Last:')[1])
    except Exception:
        spot = None
    # Data
    try:
        date_line = lines[4].split(',')[0]
        todayDate = datetime.strptime(date_line, '%a %b %d %Y')
    except Exception:
        todayDate = datetime.utcnow()
    # Tabella
    df = pd.read_csv(io.StringIO(raw), sep=",", header=None, skiprows=4)
    df.columns = ['ExpirationDate','Calls','CallLastSale','CallNet','CallBid','CallAsk','CallVol',
                  'CallIV','CallDelta','CallGamma','CallOpenInt','StrikePrice','Puts','PutLastSale',
                  'PutNet','PutBid','PutAsk','PutVol','PutIV','PutDelta','PutGamma','PutOpenInt']
    df['ExpirationDate'] = pd.to_datetime(df['ExpirationDate'], format='%a %b %d %Y') + timedelta(hours=16)
    num_cols = ['StrikePrice','CallIV','PutIV','CallGamma','PutGamma','CallOpenInt','PutOpenInt','CallDelta','PutDelta']
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
    df['StrikePrice'] = df['StrikePrice'].round(2)
    return df, spot, todayDate

def bus_day_frac(d0, d1):
    bd = max(1, np.busday_count(d0, d1))
    return bd / DAYS_IN_YEAR

# ===== Compute exposures =====
def compute_exposures(df, S_eff, today_dt, exp_selection, strike_min, strike_max, offset):
    t0 = today_dt.date()
    df['T'] = df['ExpirationDate'].dt.date.map(lambda d: bus_day_frac(t0, d))
    df['Days'] = df['ExpirationDate'].dt.date.map(lambda d: np.busday_count(t0, d))
    df['Is0DTE'] = df['Days'].eq(0)

    # Filtra scadenze
    if exp_selection:
        select_0dte = any("0DTE only" == s for s in exp_selection)
        dates_selected = [s.split(" ")[0] for s in exp_selection if s != "0DTE only"]
        if select_0dte and len(dates_selected) == 0:
            df = df[df['Is0DTE']]
        elif select_0dte and len(dates_selected) > 0:
            ds = set(pd.to_datetime(dates_selected).date)
            df = df[df['Is0DTE'] | df['ExpirationDate'].dt.date.isin(ds)]
        else:
            ds = set(pd.to_datetime(dates_selected).date)
            df = df[df['ExpirationDate'].dt.date.isin(ds)]

    # Offset sugli strike + arrotondamento al tick
    sp = df['StrikePrice'].to_numpy(dtype=float) + float(offset)
    df['StrikePrice'] = (np.round(sp / STRIKE_TICK) * STRIKE_TICK).astype(float)

    # Filtra range strike
    df = df[(df['StrikePrice'] >= strike_min) & (df['StrikePrice'] <= strike_max)]

    # Gamma Exposure
    df['CallGammaUnit'] = np.vectorize(bs_gamma)(S_eff, df['StrikePrice'], df['CallIV'], df['T'])
    df['PutGammaUnit']  = np.vectorize(bs_gamma)(S_eff, df['StrikePrice'], df['PutIV'], df['T'])
    df['CallGEX'] = df['CallGammaUnit'] * df['CallOpenInt'] * CONTRACT_SIZE * (S_eff**2) * 0.01
    df['PutGEX']  = -df['PutGammaUnit'] * df['PutOpenInt'] * CONTRACT_SIZE * (S_eff**2) * 0.01
    df['TotalGamma'] = (df['CallGEX'] + df['PutGEX']) / 1e9

    # Delta Exposure (shares equiv.)
    df['CallDeltaUnit'] = np.vectorize(bs_delta_call)(S_eff, df['StrikePrice'], df['CallIV'], df['T'])
    df['PutDeltaUnit']  = np.vectorize(bs_delta_put)( S_eff, df['StrikePrice'], df['PutIV'],  df['T'])
    df['CallDEX'] = df['CallDeltaUnit'] * df['CallOpenInt'] * CONTRACT_SIZE
    df['PutDEX']  = df['PutDeltaUnit']  * df['PutOpenInt']  * CONTRACT_SIZE
    df['TotalDEX_shares']   = df['CallDEX'] + df['PutDEX']  # lato clienti (OI)
    df['TotalDEX_notional'] = df['TotalDEX_shares'] * S_eff  # lato clienti (OI)
    df['DealerDEX_shares']   = -df['TotalDEX_shares']
    df['DealerDEX_notional'] = -df['TotalDEX_notional']
    
    return df
def maturity_weight(days: int) -> float:
    """
    Peso di scadenza in stile SpotGamma (semplificato):

    0DTE / 1DTE   → peso alto
    2–3 giorni    → medio-alto
    4–7 giorni    → medio
    8–30 giorni   → basso
    >30 giorni    → molto basso
    """
    if days <= 1:
        return 1.0
    elif days <= 3:
        return 0.8
    elif days <= 7:
        return 0.5
    elif days <= 30:
        return 0.25
    else:
        return 0.1

# ===== Gamma Profile =====
def gamma_profile(df_rows, levels, S_eff):
    if df_rows.empty:
        return levels*0.0
    K = df_rows['StrikePrice'].to_numpy()
    T = df_rows['T'].to_numpy()
    IVc = df_rows['CallIV'].to_numpy()
    IVp = df_rows['PutIV'].to_numpy()
    OIc = df_rows['CallOpenInt'].to_numpy()
    OIp = df_rows['PutOpenInt'].to_numpy()

    prof = []
    for S in levels:
        gC = np.zeros_like(K, dtype=float)
        gP = np.zeros_like(K, dtype=float)
        mask_c = (IVc > 0) & (T > 0)
        if mask_c.any():
            d1c = (np.log(S/K[mask_c])+(r-q+0.5*IVc[mask_c]**2)*T[mask_c])/(IVc[mask_c]*np.sqrt(T[mask_c]))
            gC[mask_c] = np.exp(-q*T[mask_c]) * norm.pdf(d1c) / (S*IVc[mask_c]*np.sqrt(T[mask_c]))
        mask_p = (IVp > 0) & (T > 0)
        if mask_p.any():
            d1p = (np.log(S/K[mask_p])+(r-q+0.5*IVp[mask_p]**2)*T[mask_p])/(IVp[mask_p]*np.sqrt(T[mask_p]))
            gP[mask_p] = np.exp(-q*T[mask_p]) * norm.pdf(d1p) / (S*IVp[mask_p]*np.sqrt(T[mask_p]))
        callG = gC * OIc * CONTRACT_SIZE * (S**2) * 0.01
        putG  = -gP * OIp * CONTRACT_SIZE * (S**2) * 0.01
        prof.append(np.nansum(callG + putG) / 1e9)
    return np.array(prof)

def find_zero_cross(levels, values):
    sign = np.sign(values)
    idx = np.where(np.diff(sign))[0]
    if idx.size == 0: 
        return None
    i = idx[0]
    x0, x1 = levels[i], levels[i+1]
    y0, y1 = values[i], values[i+1]
    return x0 + (0 - y0) * (x1 - x0) / (y1 - y0) if (y1-y0)!=0 else x1

# ===== Gamma Peaks & Dealer Hotspots =====
def find_gamma_peaks(agg, top_n=4):
    if agg.empty:
        return []
    agg_copy = agg.copy()
    agg_copy['AbsGEX'] = agg_copy['CallGEX'].abs() + agg_copy['PutGEX'].abs()
    peaks = agg_copy['AbsGEX'].sort_values(ascending=False).head(top_n)
    return peaks.index.tolist()



# ===== Expected Move (ATM IV) =====
def compute_expected_move(df, S_eff, today_dt, horizon_days=1):
    """
    Expected Move in stile SpotGamma (semplificato):

    - Usa la scadenza più vicina all'orizzonte scelto (horizon_days),
      privilegiando quella con più volume (CallVol + PutVol).
    - All'interno di quella scadenza usa, se possibile, la PUT più liquida
      (PutVol max). Se non ci sono put liquide, usa la CALL più liquida.
    - EM ≈ S * IV_ref * sqrt(DTE / 252)
    """
    if df.empty:
        return None, None, None, None, None

    t0 = today_dt.date()
    df2 = df.copy()

    # Giorni lavorativi alla scadenza
    df2['Days'] = df2['ExpirationDate'].dt.date.map(lambda d: np.busday_count(t0, d))
    df2 = df2[df2['Days'] >= 1]  # escludo 0DTE per EM "di respiro"
    if df2.empty:
        return None, None, None, None, None

    # Volume totale per riga e per scadenza
    df2['CallVol'] = pd.to_numeric(df2['CallVol'], errors='coerce').fillna(0.0)
    df2['PutVol']  = pd.to_numeric(df2['PutVol'],  errors='coerce').fillna(0.0)
    df2['TotalVol'] = df2['CallVol'] + df2['PutVol']

    # Scegli la scadenza più vicina all'orizzonte scelto, tra quelle più liquide
    exp_liq = (
        df2.groupby('ExpirationDate', as_index=False)
           .agg({'TotalVol': 'sum', 'Days': 'first'})
    )
    exp_liq['HorizonDiff'] = (exp_liq['Days'] - horizon_days).abs()

    # Ordine: prima scadenza più vicina all'orizzonte, poi più liquida
    exp_liq = exp_liq.sort_values(['HorizonDiff', 'TotalVol'], ascending=[True, False])
    target_exp = exp_liq.iloc[0]['ExpirationDate']
    target_days = int(exp_liq.iloc[0]['Days'])

    df_exp = df2[df2['ExpirationDate'] == target_exp].copy()
    if df_exp.empty:
        return None, None, None, None, None

    # 🔎 Limito la ricerca agli strike vicini allo spot (es. ±3%)
    moneyness_window = 0.03  # 3%
    lower_k = S_eff * (1.0 - moneyness_window)
    upper_k = S_eff * (1.0 + moneyness_window)

    df_near = df_exp[(df_exp['StrikePrice'] >= lower_k) & (df_exp['StrikePrice'] <= upper_k)].copy()
    if df_near.empty:
        # fallback: se non c'è nulla vicino allo spot, uso tutta la scadenza
        df_near = df_exp.copy()

    # Assicuro che i volumi siano numerici
    df_near['CallVol'] = pd.to_numeric(df_near['CallVol'], errors='coerce').fillna(0.0)
    df_near['PutVol']  = pd.to_numeric(df_near['PutVol'],  errors='coerce').fillna(0.0)

    iv_call_avg = np.nan
    iv_put_avg  = np.nan

    # Media pesata IV CALL per volume
    mask_call = df_near['CallVol'] > 0
    if mask_call.any():
        w_call = df_near.loc[mask_call, 'CallVol']
        iv_call_avg = np.average(df_near.loc[mask_call, 'CallIV'], weights=w_call)

    # Media pesata IV PUT per volume
    mask_put = df_near['PutVol'] > 0
    if mask_put.any():
        w_put = df_near.loc[mask_put, 'PutVol']
        iv_put_avg = np.average(df_near.loc[mask_put, 'PutIV'], weights=w_put)

    # Scelgo IV di riferimento
    if np.isfinite(iv_call_avg) and np.isfinite(iv_put_avg):
        iv_ref = float((iv_call_avg + iv_put_avg) / 2.0)
    elif np.isfinite(iv_call_avg):
        iv_ref = float(iv_call_avg)
    elif np.isfinite(iv_put_avg):
        iv_ref = float(iv_put_avg)
    else:
        return None, None, None, None, None
# Normalizza se IV è in percento (tipo 20 = 20%) invece che decimale (0.20)
    if iv_ref > 3:
        iv_ref = iv_ref / 100.0

    # ✅ Orizzonte EM scelto dall'utente, non tutta la DTE della scadenza
    T = max(0.0, horizon_days / DAYS_IN_YEAR)
    if T == 0 or iv_ref == 0 or S_eff <= 0:
        return None, None, None, None, None

    scale_factor = 0.5

    em_abs = S_eff * iv_ref * np.sqrt(T) * scale_factor
    em_pct = (iv_ref * np.sqrt(T) * scale_factor) * 100.0

    return em_abs, em_pct, iv_ref, horizon_days, target_exp
# ===== UI =====
st.title("📊 Volusia Trading - Options Flow Analytics Dashboard")

uploaded = st.sidebar.file_uploader("Carica file CBOE CSV", type="csv")
if not uploaded:
    st.info("Carica un CSV per iniziare.")
    st.stop()

df_raw, spot_from_file, today_dt = parse_cboe_csv(uploaded)
if spot_from_file is None:
    st.error("Impossibile leggere Spot dal file.")
    st.stop()

# Sidebar
offset = st.sidebar.number_input("Offset (shift strike & spot)", value=0.0, step=1.0)

S_eff = float(spot_from_file + offset)
st.sidebar.caption(f"Spot file: {spot_from_file:.2f} → Spot eff.: {S_eff:.2f}")

unique_dates = sorted(df_raw['ExpirationDate'].unique())
labels = [f"{pd.to_datetime(d).date()}" for d in unique_dates]
exp_selection = st.sidebar.multiselect("Scadenze", options=labels, default=labels)

all_strikes = df_raw['StrikePrice'].dropna()
min_s, max_s = float(all_strikes.min()), float(all_strikes.max())
col1, col2 = st.sidebar.columns(2)
strike_min = col1.number_input("Strike Min", value=max(min_s, S_eff*0.85))
strike_max = col2.number_input("Strike Max", value=min(max_s, S_eff*1.15))

wall_method = st.sidebar.radio(
    "Metodo per Call/Put Wall",
    options=["GEX", "OI", "Maturity weighted"],
    index=0
)

# Expected move horizon
em_days = st.sidebar.number_input("Expected Move: orizzonte (giorni)", value=1, min_value=1, max_value=30, step=1)

# Compute
df = compute_exposures(df_raw.copy(), S_eff, today_dt, exp_selection, strike_min, strike_max, offset)
agg = df.groupby('StrikePrice', as_index=True).sum(numeric_only=True)

# Levels
call_wall, put_wall = None, None
if not agg.empty:
    if wall_method == "GEX":
        if (agg['CallGEX'] > 0).any():
            call_wall = float(agg['CallGEX'].idxmax())
        if (agg['PutGEX'] < 0).any():
            put_wall = float(agg['PutGEX'].idxmin())
    else:
        if 'CallOpenInt' in agg.columns and not agg['CallOpenInt'].empty:
            call_wall = float(agg['CallOpenInt'].idxmax())
        if 'PutOpenInt' in agg.columns and not agg['PutOpenInt'].empty:
            put_wall = float(agg['PutOpenInt'].idxmax())

abs_gamma_bn = (np.abs(df['CallGEX']).sum() + np.abs(df['PutGEX']).sum())/1e9
net_gamma_bn = df['TotalGamma'].sum()
levels = np.linspace(strike_min, strike_max, 80)
gprof = gamma_profile(df, levels, S_eff)
zero_gamma = find_zero_cross(levels, gprof)

# Delta exposure aggregate (notional Bn)
net_dex_notional_bn  = df['DealerDEX_notional'].sum() / 1e9
call_dex_notional_bn = -(df['CallDEX'] * S_eff).sum() / 1e9  # lato dealer
put_dex_notional_bn  = -(df['PutDEX']  * S_eff).sum() / 1e9  # lato dealer

if net_dex_notional_bn > 0:
    regime_text = "Dealer LONG delta (bias ribassista)"
else:
    regime_text = "Dealer SHORT delta (bias rialzista)"

tilt_text = f"Regime Dealer Delta: **{regime_text}** — Net Dealer DEX: {net_dex_notional_bn:.2f} Bn"


gamma_peaks = find_gamma_peaks(agg, top_n=4) if not agg.empty else []


# Expected Move (SpotGamma-style semplificato)
em_abs, em_pct, iv_ref, em_days_eff, em_exp_date = compute_expected_move(
    df_raw, S_eff, today_dt, horizon_days=em_days
)

# Metrics (row 1)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Net Gamma", f"{net_gamma_bn:.2f} Bn")
k2.metric("ABS Gamma", f"{abs_gamma_bn:.2f} Bn")
k3.metric("Gamma Flip", f"{zero_gamma:,.0f}" if zero_gamma is not None and not np.isnan(zero_gamma) else "n/d")

if em_abs is not None:
    label_em = f"Expected Move (~{em_days_eff}d)"
    k4.metric(label_em, f"±{em_abs:,.0f} ({em_pct:.2f}%)")
else:
    k4.metric("Expected Move", "n/d")

# Metrics (row 2: Delta)
d1, d2, d3 = st.columns(3)
d1.metric("Net  Dealer DEX (notional)", f"{net_dex_notional_bn:.2f} Bn")


# ===== Tabs =====
tab1, tab2, tab3, tab4 = st.tabs([
    "Total (Net) GEX",
    "Call vs Put GEX",
    "Gamma Profile vs Prezzo",
    "Dealer Delta Exposure"
])

# --- Tab1: Net GEX Vertical ---
with tab1:
    if not agg.empty:
        dfAgg_reset = agg.reset_index()
        fig = px.bar(
            dfAgg_reset, x="TotalGamma", y="StrikePrice",
            orientation="h",
            hover_data={"StrikePrice": True, "TotalGamma": ":.3f",
                        "CallGEX": ":.0f", "PutGEX": ":.0f"},
            labels={"TotalGamma":"Gamma ($Bn per 1% move)", "StrikePrice":"Strike"},
            title=f"Gamma Exposure Profile (Net GEX) — Walls: {wall_method}"
        )
        fig.update_layout(height=1000)
        fig.add_hline(y=S_eff, line=dict(color="red", dash="dash"), annotation_text=f"Spot {S_eff:,.0f}")
        if call_wall: fig.add_hline(y=call_wall, line=dict(color="green", dash="dot"), annotation_text=f"Call Wall {call_wall:,.0f}")
        if put_wall:  fig.add_hline(y=put_wall,  line=dict(color="orange", dash="dot"), annotation_text=f"Put Wall {put_wall:,.0f}")
        if zero_gamma: fig.add_hline(y=zero_gamma, line=dict(color="purple", dash="dot"), annotation_text=f"Gamma Flip {zero_gamma:,.0f}")
        for i, gp in enumerate(gamma_peaks, start=1):
            fig.add_hline(y=gp, line=dict(color="blue", dash="dash"), annotation_text=f"Gamma Peak #{i}")
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Nessun dato nel range selezionato.")

# --- Tab2: Call vs Put GEX ---
with tab2:
    if not agg.empty:
        dfAgg_reset = agg.reset_index()
        fig_cp = go.Figure()
        fig_cp.add_trace(go.Bar(
            x=dfAgg_reset['CallGEX']/1e9, y=dfAgg_reset['StrikePrice'],
            name="Call GEX", orientation="h", marker_color="blue"
        ))
        fig_cp.add_trace(go.Bar(
            x=dfAgg_reset['PutGEX']/1e9, y=dfAgg_reset['StrikePrice'],
            name="Put GEX", orientation="h", marker_color="red"
        ))
        
        fig_cp.update_layout(
            barmode="overlay",
            title="Call vs Put Gamma per Strike",
            xaxis_title="Gamma ($Bn per 1% move)",
            yaxis_title="Strike",
            height=1000
        )
        st.plotly_chart(fig_cp, use_container_width=True)
    else:
        st.info("Nessun dato nel range selezionato.")

# --- Tab3: Gamma Profile vs Prezzo ---
with tab3:
    if len(gprof) > 0:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=levels, y=gprof, mode="lines", name="Net Gamma (Bn)"))
        fig2.add_vline(x=S_eff, line=dict(color="red", dash="dash"), annotation_text=f"Spot {S_eff:,.0f}")
        if zero_gamma: fig2.add_vline(x=zero_gamma, line=dict(color="purple", dash="dot"), annotation_text=f"Gamma Flip {zero_gamma:,.0f}")
        fig2.add_hline(y=0, line=dict(color="gray", width=1))
        for gp in gamma_peaks:
            fig2.add_vline(x=gp, line=dict(color="blue", dash="dash"), annotation_text=f"Gamma Peak {gp:,.0f}")
        
        fig2.update_layout(
            title="Gamma Profile vs Prezzo",
            xaxis_title="Prezzo indice",
            yaxis_title="Gamma (Bn)",
            hovermode="x unified",
            height=600
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Profilo non disponibile per i filtri selezionati.")

# --- Tab4: Dealer Delta Exposure ---
with tab4:
    if not agg.empty:
       # Aggrega DEX lato dealer per strike (notional Bn)
        agg_dex_dealer = df.groupby('StrikePrice', as_index=True)[['DealerDEX_notional']].sum()
        dfDex = agg_dex_dealer.copy()
        dfDex['DealerDEX_Bn'] = dfDex['DealerDEX_notional'] / 1e9
        dfDex = dfDex.reset_index()

        fig_dx = go.Figure()
        fig_dx.add_trace(go.Bar(
            x=dfDex['DealerDEX_Bn'],
            y=dfDex['StrikePrice'],
            name="Net Dealer DEX (Bn)",
            orientation="h"
        ))
        fig_dx.add_hline(
            y=S_eff,
            line=dict(color="red", dash="dash"),
            annotation_text=f"Spot {S_eff:,.0f}"
        )
        fig_dx.update_layout(
            title="Dealer Delta Exposure (Net Notional Bn) per Strike",
            xaxis_title="Net Dealer DEX (Bn notional)",
            yaxis_title="Strike",
            height=1000
        )
        st.plotly_chart(fig_dx, use_container_width=True)

        if net_dex_notional_bn > 0:
            regime_text = "Dealer LONG delta (Favorite pressioni ribassiste)"
        else:
            regime_text = "Dealer SHORT delta (Favorite pressioni rialziste)"

        tilt_text = f"Regime Dealer Delta: **{regime_text}** — Net Dealer DEX: {net_dex_notional_bn:.2f} Bn"
        st.markdown(tilt_text)

    else:
        st.info("Nessun dato nel range selezionato.")
        st.markdown(tilt_text)
    
        

# ===== Tabella livelli chiave =====
with st.expander("📋 Livelli Chiave"):
    st.write("### Walls & Gamma")
    st.write(f"- Call Wall: {call_wall if call_wall else 'n/d'}")
    st.write(f"- Put Wall: {put_wall if put_wall else 'n/d'}")
    st.write(f"- Gamma Flip: {zero_gamma if zero_gamma else 'n/d'}")

    st.write("### Gamma Peaks (Top 4)")
    if gamma_peaks:
        for i, gp in enumerate(gamma_peaks, start=1):
            st.write(f"- Gamma Peak #{i}: {gp}")
    else:
        st.write("- n/d")

    

if em_abs is not None:
        label_em = f"### Expected Move ( ~{em_days_eff}d)"
        st.write(label_em)
        
        st.write(
            f"- Move atteso: ±{em_abs:,.0f} ({em_pct:.2f}%) "
            f"— Range: {S_eff-em_abs:,.0f} / {S_eff+em_abs:,.0f}"
        )
