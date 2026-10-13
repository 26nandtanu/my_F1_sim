"""
F1 Race Strategy Simulator (interactive)

Install:  pip install streamlit plotly pandas numpy fastf1
Run:      streamlit run f1_strategy_app.py
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="F1 Strategy Lab", page_icon="🏁", layout="wide")

try:
    import fastf1

    os.makedirs("cache", exist_ok=True)
    fastf1.Cache.enable_cache("cache")
    HAS_FASTF1 = True
except ImportError:
    HAS_FASTF1 = False

DRIVERS = {
    "VER": "Max Verstappen", "HAM": "Lewis Hamilton", "NOR": "Lando Norris",
    "LEC": "Charles Leclerc", "PIA": "Oscar Piastri", "RUS": "George Russell",
    "SAI": "Carlos Sainz", "ALO": "Fernando Alonso", "PER": "Sergio Perez",
    "GAS": "Pierre Gasly",
}

DEFAULT_TYRES = {
    "SOFT": {"base": 79.8, "deg": 0.18},
    "MED": {"base": 80.8, "deg": 0.08},
    "HARD": {"base": 82.0, "deg": 0.03},
}
TYRE_COLORS = {"SOFT": "#ff3333", "MED": "#ffd12e", "HARD": "#f0f0f0"}
COLOR_A, COLOR_B = "#00ffb9", "#ff0055"
TEMPLATE = "plotly_dark"

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem;}
    div[data-testid="stMetric"] {
        background: #14171c; border: 1px solid #262b33;
        padding: 12px 16px; border-radius: 12px;
    }
    h1 {letter-spacing: 0.5px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# FastF1 calibration (cached so it only hits the network once per race)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading season calendar…")
def load_schedule(year: int):
    """Returns [(round_number, event_name), ...] for completed/scheduled races."""
    sched = fastf1.get_event_schedule(year, include_testing=False)
    return [(int(r.RoundNumber), str(r.EventName)) for r in sched.itertuples()]


@st.cache_data(show_spinner="Loading FastF1 session…")
def load_session_data(year: int, rnd: int):
    """
    Returns (fastest_lap_s, {code: pace_offset}, event_name, {code: label}).
    The driver grid comes straight from the race results, ordered by finish.
    """
    session = fastf1.get_session(year, rnd, "R")
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = session.laps
    fastest = laps.pick_fastest()["LapTime"].total_seconds()

    results = session.results.sort_values("Position")
    drivers, offsets = {}, {}
    for _, row in results.iterrows():
        code = str(row["Abbreviation"])
        drivers[code] = f"{row['FullName']} · {row['TeamName']}"
        try:
            lap = laps.pick_drivers(code).pick_fastest()  # fastf1 >= 3.1
            offsets[code] = lap["LapTime"].total_seconds() - fastest
        except Exception:
            offsets[code] = 0.0
    return fastest, offsets, session.event["EventName"], drivers


# ----------------------------------------------------------------------------
# Simulation core
# ----------------------------------------------------------------------------
def simulate(total_laps, pit_loss, tyres, strat, pace_offset=0.0, fuel_effect=0.0):
    """
    strat = {"start": "MED", "stops": [(pit_lap, "HARD"), ...]}
    A stop on pit_lap means: the car pits at the end of that lap, and the
    NEXT lap (out-lap) is on the new tyre and pays the pit-loss.
    """
    stops = sorted(strat["stops"], key=lambda s: s[0])
    rows = []
    total = 0.0
    for lap in range(1, total_laps + 1):
        tyre, stint_start, pit_add = strat["start"], 1, 0.0
        for pit_lap, new_tyre in stops:
            if lap > pit_lap:
                tyre, stint_start = new_tyre, pit_lap + 1
                pit_add = pit_loss if lap == pit_lap + 1 else 0.0
        age = lap - stint_start
        deg_pen = tyres[tyre]["deg"] * age
        lap_time = (tyres[tyre]["base"] + deg_pen + pace_offset
                    - fuel_effect * (lap - 1) + pit_add)
        total += lap_time
        rows.append((lap, tyre, age, deg_pen, lap_time, total, pit_add > 0))
    return pd.DataFrame(
        rows, columns=["lap", "tyre", "age", "deg_penalty", "lap_time", "cumulative", "out_lap"]
    )


# ----------------------------------------------------------------------------
# Sidebar: global settings
# ----------------------------------------------------------------------------
st.title("🏁 F1 Strategy Lab")
st.caption("Compare pit strategies, tyres and drivers with a simple degradation model.")

with st.sidebar:
    st.header("Race settings")
    total_laps = st.slider("Race distance (laps)", 10, 78, 30)
    pit_loss = st.slider("Pit lane time loss (s)", 15.0, 30.0, 22.0, 0.5)
    fuel_effect = st.slider("Fuel burn gain (s/lap)", 0.0, 0.08, 0.0, 0.005,
                            help="Cars get lighter, so laps get quicker. Affects both drivers equally.")

    tyres = {k: dict(v) for k, v in DEFAULT_TYRES.items()}
    with st.expander("Tyre model (base pace & degradation)"):
        for comp in tyres:
            st.markdown(f"**{comp}**")
            c1, c2 = st.columns(2)
            tyres[comp]["base"] = c1.number_input(
                "Base (s)", 60.0, 120.0, tyres[comp]["base"], 0.1, key=f"base_{comp}")
            tyres[comp]["deg"] = c2.number_input(
                "Deg (s/lap)", 0.0, 0.5, tyres[comp]["deg"], 0.01, key=f"deg_{comp}")

    st.header("Real data (FastF1)")
    use_real = st.toggle("Load drivers & pace from a real race", value=HAS_FASTF1,
                         disabled=not HAS_FASTF1)
    if not HAS_FASTF1:
        st.caption("FastF1 not installed → `pip install fastf1`")

    # Fallback grid (used offline / when FastF1 is off)
    drivers = dict(DRIVERS)
    calib_offsets = {}
    grid_key = "static"

    if use_real and HAS_FASTF1:
        year = st.number_input("Season", 2018, 2026, 2025, 1)
        try:
            events = load_schedule(int(year))
            rnd = st.selectbox("Grand Prix", [r for r, _ in events],
                               format_func=lambda r: f"R{r} · {dict(events)[r]}")
            fastest, calib_offsets, event_name, loaded = load_session_data(int(year), int(rnd))
            drivers = loaded
            grid_key = f"{year}-{rnd}"
            shift = fastest - tyres["SOFT"]["base"]
            for comp in tyres:
                tyres[comp]["base"] += shift
            st.success(f"{event_name} {year}: {len(drivers)} drivers loaded\n\n"
                       f"Fastest lap {fastest:.2f}s, base pace recalibrated.")
        except Exception as e:
            st.warning(f"Couldn't load that session ({e}). Using the built-in driver list.")


# ----------------------------------------------------------------------------
# Driver strategy panels
# ----------------------------------------------------------------------------
def driver_panel(col, label, default_idx, default_start, default_stops, color):
    with col:
        st.markdown(f"<h3 style='color:{color};margin-bottom:0'>{label}</h3>",
                    unsafe_allow_html=True)
        codes = list(drivers)
        code = st.selectbox(
            "Driver", codes, index=min(default_idx, len(codes) - 1),
            format_func=lambda c: f"{c} — {drivers[c]}",
            key=f"{label}_drv_{grid_key}")  # key changes with the race → no stale picks
        start = st.selectbox("Starting tyre", list(tyres),
                             index=list(tyres).index(default_start), key=f"{label}_start")
        n_stops = st.radio("Pit stops", [0, 1, 2], index=min(len(default_stops), 2),
                           horizontal=True, key=f"{label}_n")
        stops = []
        for i in range(n_stops):
            c1, c2 = st.columns([2, 1])
            d_lap, d_tyre = default_stops[i] if i < len(default_stops) else (
                min(total_laps - 1, 11 * (i + 2)), "HARD")
            lap = c1.slider(f"Stop {i + 1} lap", 1, total_laps - 1,
                            min(d_lap, total_laps - 1), key=f"{label}_s{i}_{total_laps}")
            tyre = c2.selectbox(f"Tyre {i + 1}", list(tyres),
                                index=list(tyres).index(d_tyre), key=f"{label}_t{i}")
            stops.append((lap, tyre))
        stops.sort(key=lambda s: s[0])

        compounds = {start, *[t for _, t in stops]}
        if len(compounds) < 2:
            st.warning("Dry-race rule: use at least two different compounds.")
        if len({l for l, _ in stops}) < len(stops):
            st.warning("Two stops are on the same lap.")

        default_off = calib_offsets.get(code, 0.0)
        offset = st.number_input("Driver pace offset (s/lap)", -2.0, 2.0,
                                 round(float(default_off), 3), 0.01,
                                 key=f"{label}_off_{code}_{use_real}",
                                 help="Auto-filled from FastF1 fastest lap when calibration is on.")
    return {"label": label, "code": code, "start": start, "stops": stops,
            "offset": offset, "color": color}


col_a, col_b = st.columns(2)
cfg_a = driver_panel(col_a, "Driver A", 0, "MED", [(11, "HARD")], COLOR_A)
cfg_b = driver_panel(col_b, "Driver B", 1, "MED", [(17, "HARD")], COLOR_B)

sim_a = simulate(total_laps, pit_loss, tyres, cfg_a, cfg_a["offset"], fuel_effect)
sim_b = simulate(total_laps, pit_loss, tyres, cfg_b, cfg_b["offset"], fuel_effect)
name_a = f"{cfg_a['code']} (A)"
name_b = f"{cfg_b['code']} (B)"

# positive = A ahead, negative = B ahead
gap = sim_b["cumulative"].to_numpy() - sim_a["cumulative"].to_numpy()

# ----------------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------------
st.divider()
final_gap = gap[-1]
winner = name_a if final_gap > 0 else name_b if final_gap < 0 else "Dead heat"
peak_lap = int(sim_a["lap"][np.argmax(np.abs(gap))])

k1, k2, k3, k4 = st.columns(4)
k1.metric("Projected winner", winner, f"{abs(final_gap):.3f}s margin")
k2.metric(f"{cfg_a['code']} total", f"{sim_a['cumulative'].iloc[-1] / 60:.2f} min",
          f"best {sim_a['lap_time'].min():.2f}s", delta_color="off")
k3.metric(f"{cfg_b['code']} total", f"{sim_b['cumulative'].iloc[-1] / 60:.2f} min",
          f"best {sim_b['lap_time'].min():.2f}s", delta_color="off")
k4.metric("Biggest gap", f"{abs(gap[peak_lap - 1]):.2f}s", f"lap {peak_lap}", delta_color="off")

# ----------------------------------------------------------------------------
# Comparison charts
# ----------------------------------------------------------------------------
METRICS = {
    "Race gap (B − A)": None,
    "Lap time": ("lap_time", "Lap time (s)"),
    "Cumulative race time": ("cumulative", "Race time (s)"),
    "Tyre age": ("age", "Laps on tyre"),
    "Tyre degradation penalty": ("deg_penalty", "Time lost to wear (s)"),
}


def pit_lines(fig):
    for cfg in (cfg_a, cfg_b):
        for lap, tyre in cfg["stops"]:
            fig.add_vline(x=lap + 0.5, line_dash="dot", line_color=cfg["color"], opacity=0.7,
                          annotation_text=f"{cfg['code']} → {tyre}",
                          annotation_font_color=cfg["color"], annotation_position="top")


tab_cmp, tab_stints, tab_sweep, tab_data = st.tabs(
    ["📈 Compare", "🛞 Stints", "🔥 Pit-window sweep", "📋 Data"])

with tab_cmp:
    chosen = st.multiselect("Metrics to display", list(METRICS), default=["Race gap (B − A)"])
    if not chosen:
        st.info("Pick at least one metric.")
    for metric in chosen:
        fig = go.Figure()
        laps = sim_a["lap"]
        if METRICS[metric] is None:
            fig.add_hline(y=0, line_dash="dash", line_color="#666")
            fig.add_trace(go.Scatter(x=laps, y=np.clip(gap, 0, None), fill="tozeroy",
                                     line=dict(width=0), fillcolor="rgba(0,255,185,0.18)",
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=laps, y=np.clip(gap, None, 0), fill="tozeroy",
                                     line=dict(width=0), fillcolor="rgba(255,0,85,0.18)",
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=laps, y=gap, mode="lines", name="Gap",
                                     line=dict(color="#ffffff", width=3),
                                     hovertemplate="Lap %{x}<br>%{y:+.2f}s<extra></extra>"))
            fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.98, showarrow=False,
                               text=f"▲ {cfg_a['code']} ahead", font=dict(color=COLOR_A))
            fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.02, showarrow=False,
                               text=f"▼ {cfg_b['code']} ahead", font=dict(color=COLOR_B))
            ytitle = "Gap (s)  [+ = A ahead]"
        else:
            col_name, ytitle = METRICS[metric]
            for sim, cfg, nm in ((sim_a, cfg_a, name_a), (sim_b, cfg_b, name_b)):
                fig.add_trace(go.Scatter(x=sim["lap"], y=sim[col_name], mode="lines", name=nm,
                                         line=dict(color=cfg["color"], width=2.5)))
        pit_lines(fig)
        fig.update_layout(template=TEMPLATE, title=metric, height=380,
                          xaxis_title="Lap", yaxis_title=ytitle,
                          margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
        st.plotly_chart(fig, use_container_width=True)

with tab_stints:
    fig = go.Figure()
    for sim, nm in ((sim_b, name_b), (sim_a, name_a)):
        # collapse laps into contiguous stints
        stint_id = (sim["tyre"] != sim["tyre"].shift()).cumsum()
        for _, grp in sim.groupby(stint_id):
            comp = grp["tyre"].iloc[0]
            fig.add_trace(go.Bar(
                y=[nm], x=[len(grp)], base=[grp["lap"].iloc[0] - 1], orientation="h",
                marker=dict(color=TYRE_COLORS[comp], line=dict(color="#111", width=2)),
                text=f"{comp} ({len(grp)}L)", textposition="inside",
                textfont=dict(color="#000", size=13), showlegend=False,
                hovertemplate=f"{comp}: laps {grp['lap'].iloc[0]}–{grp['lap'].iloc[-1]}<extra></extra>"))
    fig.update_layout(template=TEMPLATE, height=240, barmode="overlay",
                      xaxis=dict(title="Lap", range=[0, total_laps]),
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with tab_sweep:
    st.caption("Final gap for every pit-lap combination, using each driver's selected tyres "
               "(first stop tyre, or HARD if no stop). Green = Driver A wins.")
    tyre_a = cfg_a["stops"][0][1] if cfg_a["stops"] else "HARD"
    tyre_b = cfg_b["stops"][0][1] if cfg_b["stops"] else "HARD"
    sweep = list(range(2, total_laps - 1))
    grid = np.zeros((len(sweep), len(sweep)))
    for i, pb in enumerate(sweep):          # rows = B pit lap
        for j, pa in enumerate(sweep):      # cols = A pit lap
            ta = simulate(total_laps, pit_loss, tyres,
                          {"start": cfg_a["start"], "stops": [(pa, tyre_a)]},
                          cfg_a["offset"], fuel_effect)["cumulative"].iloc[-1]
            tb = simulate(total_laps, pit_loss, tyres,
                          {"start": cfg_b["start"], "stops": [(pb, tyre_b)]},
                          cfg_b["offset"], fuel_effect)["cumulative"].iloc[-1]
            grid[i, j] = tb - ta
    lim = max(abs(grid).max(), 0.01)
    fig = go.Figure(go.Heatmap(
        z=grid, x=sweep, y=sweep, zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, COLOR_B], [0.5, "#1b1b1b"], [1, COLOR_A]],
        colorbar=dict(title="Gap (s)"),
        hovertemplate=f"{cfg_a['code']} pits L%{{x}}<br>{cfg_b['code']} pits L%{{y}}"
                      "<br>Final gap %{z:+.2f}s<extra></extra>"))
    fig.update_layout(template=TEMPLATE, height=520,
                      xaxis_title=f"{cfg_a['code']} pit lap", yaxis_title=f"{cfg_b['code']} pit lap",
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with tab_data:
    merged = sim_a.merge(sim_b, on="lap", suffixes=(f"_{cfg_a['code']}_A", f"_{cfg_b['code']}_B"))
    merged["gap_B_minus_A"] = gap
    st.dataframe(merged.round(3), use_container_width=True, height=420)
    st.download_button("Download CSV", merged.to_csv(index=False), "f1_strategy.csv", "text/csv")