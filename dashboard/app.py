"""Training and live-play dashboard (PS-AI-02: placement heatmap and win rate from epoch 0 to final).

    streamlit run dashboard/app.py        # http://127.0.0.1:8501

Run it from the repository root so Streamlit picks up .streamlit/config.toml (localhost only,
headless, no usage statistics).

Reads runs/metrics.jsonl (training), runs/eval_baselines*.json (held-out results) and, while the
agent is playing on a phone, runs/live_state.json and runs/live.jsonl. Every chart has a table or a
sentence next to it with the same information, so nothing depends on seeing colour or the chart.
"""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` only puts dashboard/ on the path
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import data  # noqa: E402

LIVE_REFRESH_S = 1.0

st.set_page_config(page_title="CR Agent dashboard", page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_jsonl(path: str, mtime: float) -> list[dict]:  # noqa: ARG001 - mtime is the cache key
    """Parse a JSON-lines file once per modification time instead of on every rerun."""
    return data.read_jsonl(Path(path))


def read_jsonl_cached(path: Path) -> list[dict]:
    mtime = path.stat().st_mtime if path.exists() else 0.0
    return _cached_jsonl(str(path), mtime)


@st.cache_data(show_spinner=False)
def card_names() -> dict[str, str]:
    return data.load_card_names()


def arena_overlay() -> tuple[alt.Chart, alt.Chart]:
    """River band (gaps = bridges) and tower outlines, drawn over an 18x32 tile heatmap."""
    river = pd.DataFrame(
        [(c, r) for r in (15, 16) for c in range(data.COLS) if c not in (2, 3, 4, 13, 14, 15)], columns=["col", "row"]
    )
    riv = alt.Chart(river).mark_rect(color="#7fb2e5", opacity=0.55).encode(x="col:O", y="row:O")
    princess = ((2, 5, "enemy"), (13, 5, "enemy"), (2, 24, "mine"), (13, 24, "mine"))
    towers = pd.DataFrame(
        [(c, r, side) for c0, r0, side in princess for c in range(c0, c0 + 3) for r in range(r0, r0 + 3)]
        + [(c, r, "enemy") for c in range(7, 11) for r in range(1, 5)]
        + [(c, r, "mine") for c in range(7, 11) for r in range(27, 31)],
        columns=["col", "row", "side"],
    )
    tw = (
        alt.Chart(towers)
        .mark_rect(filled=False, strokeWidth=1.5)
        .encode(
            x="col:O",
            y="row:O",
            stroke=alt.Stroke(
                "side:N", title="Towers", scale=alt.Scale(domain=["mine", "enemy"], range=["#1f6fd1", "#c62828"])
            ),
            strokeDash=alt.StrokeDash("side:N", legend=None, scale=alt.Scale(range=[[1, 0], [3, 2]])),
        )
    )
    return riv, tw


def tile_heatmap(hm: pd.DataFrame, value: str, title: str, fmt: str) -> alt.Chart:
    """18x32 arena heatmap of `value`, with zero tiles drawn in a neutral colour."""
    return (
        alt.Chart(hm)
        .mark_rect(stroke="#00000010", strokeWidth=0.5)
        .encode(
            x=alt.X("col:O", title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("row:O", title=None, axis=alt.Axis(labels=False, ticks=False)),
            color=alt.condition(
                f"datum.{value} > 0",
                alt.Color(f"{value}:Q", title=title, scale=alt.Scale(scheme="blues"), legend=alt.Legend(format=fmt)),
                alt.value("#eef3ea"),
            ),
            tooltip=[
                alt.Tooltip("col:O", title="Column"),
                alt.Tooltip("row:O", title="Row"),
                alt.Tooltip(f"{value}:Q", format=fmt, title=title),
            ],
        )
    )


# --------------------------------------------------------------------------- held-out results
def render_final_results() -> None:
    """Render the held-out 1,000-game evaluation metrics and inference latency."""
    st.header("Final evaluation: 1,000 held-out games per opponent")
    res = data.final_results()
    if res.empty:
        st.info("No held-out evaluation yet: run `python -m agent.eval_baselines --games 1000`.")
        return
    random_row = res[res["Opponent"] == data.OPPONENT_LABEL["random"]]
    bot_row = res[res["Opponent"] == data.OPPONENT_LABEL["bot"]]
    c1, c2, c3 = st.columns(3)
    # The "untrained" line is a reference value, not a change, so it is shown without an up/down
    # arrow or a red/green colour (delta_color="off").
    if not random_row.empty:
        r = random_row.iloc[0]
        c1.metric(
            "vs random bot", f"{r['Final model']:.1%}", f"untrained: {r['Untrained (epoch 0)']:.1%}", delta_color="off"
        )
    if not bot_row.empty:
        r = bot_row.iloc[0]
        c2.metric(
            "vs scripted bot",
            f"{r['Final model']:.1%}",
            f"untrained: {r['Untrained (epoch 0)']:.1%}",
            delta_color="off",
        )
    latency = data.read_json(data.LATENCY)
    if latency:
        c3.metric(
            f"Model inference per decision (1 CPU thread, {latency.get('machine', '?')})",
            f"{latency['ms_mean']:.2f} ms",
            f"p95 {latency['ms_p95']:.2f} ms",
            delta_color="off",
            help="Policy network only. Screen capture and screen reading on the phone take longer; "
            "see the live play log below.",
        )
    st.dataframe(
        res.style.format({"Untrained (epoch 0)": "{:.1%}", "Final model": "{:.1%}"}, na_rep="-"),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Seeds start at 10,000,000 and were never used in training. 95% intervals are Wilson intervals. "
        "These 1,000-game numbers are the headline results; the per-epoch curve below uses 200 games "
        "per point and swings by several points."
    )


# --------------------------------------------------------------------------- training curve
def _render_training_chart(df: pd.DataFrame, s: dict[str, object]) -> None:
    """Render the Altair win-rate-by-epoch chart with an accessible text summary."""
    st.subheader("Win rate vs the scripted bot, by epoch (200 games each)")
    phases = list(data.PHASE_COLORS)
    base = alt.Chart(df).encode(
        x=alt.X("step:Q", title="Epoch (0 = random init, continuous across phases)", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("win_rate:Q", title="Win rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "phase_label:N",
            title="Phase",
            scale=alt.Scale(domain=[data.PHASE_LABEL[k] for k in phases], range=[data.PHASE_COLORS[k] for k in phases]),
        ),
    )
    points = base.mark_point(size=80, filled=True).encode(
        shape=alt.Shape(
            "phase_label:N",
            scale=alt.Scale(domain=[data.PHASE_LABEL[k] for k in phases], range=[data.PHASE_SHAPES[k] for k in phases]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("step:Q", title="Epoch"),
            alt.Tooltip("phase_label:N", title="Phase"),
            alt.Tooltip("win_rate:Q", format=".1%", title="Win"),
            alt.Tooltip("draw_rate:Q", format=".1%", title="Draw"),
            alt.Tooltip("cards_per_game:Q", format=".1f", title="Cards / game"),
        ],
    )
    teacher = (
        alt.Chart(pd.DataFrame({"y": [data.TEACHER_WIN], "t": [f"teacher (bot mirrored) {data.TEACHER_WIN:.1%}"]}))
        .mark_rule(strokeDash=[4, 4], color="#666")
        .encode(y="y:Q")
    )
    teacher_label = teacher.mark_text(align="left", dx=4, dy=-6, color="#666").encode(x=alt.value(0), text="t:N")
    chart = (base.mark_line(strokeWidth=2) + points + teacher + teacher_label).properties(
        height=320, title="Win rate by epoch; marker shape shows the phase"
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Text version: {s['start_win']:.0%} at random init, {s['best_win']:.1%} at best (epoch {s['best_step']}), "
        f"{s['latest_win']:.1%} at the last epoch. Circles = imitation, squares = PPO vs bot, "
        "triangles = PPO self-play. The dashed line is the teacher being imitated."
    )


def render_training(df: pd.DataFrame) -> None:
    """Render training KPIs, win-rate curve, and per-epoch data table."""
    st.header("Training: random init to final checkpoint")
    if df.empty:
        st.info("No training metrics yet: run `python -m agent.train_bc`.")
        return
    s = data.training_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Random init win rate", f"{s['start_win']:.0%}")
    c2.metric("Latest epoch win rate", f"{s['latest_win']:.1%}", f"{(s['latest_win'] - s['start_win']) * 100:+.1f} pts")
    c3.metric("Best epoch", f"{s['best_win']:.1%}", f"epoch {s['best_step']} ({s['best_phase']})", delta_color="off")
    c4.metric("Epochs logged", f"{s['epochs']}")
    _render_training_chart(df, s)
    cols = [
        "step",
        "phase_label",
        "loss",
        "val_loss",
        "val_gate_acc",
        "val_tile_acc",
        "kl_bc",
        "ent",
        "win_rate",
        "draw_rate",
        "cards_per_game",
    ]
    with st.expander("Data table: losses and win rate for every epoch"):
        st.dataframe(df[[c for c in cols if c in df]].style.format(precision=3), width="stretch", hide_index=True)


def render_heatmap(df: pd.DataFrame) -> None:
    """Render the evaluation card-placement heatmap and top-tile table."""
    st.subheader("Where the agent deploys cards (evaluation games)")
    if df.empty or "heatmap" not in df:
        st.info("No placement data yet.")
        return
    options = [f"{int(r.step)}: {r.phase_label} epoch {int(r.epoch)}" for r in df.itertuples()]
    pick = st.select_slider("Epoch shown in the heatmap", options=options, value=options[-1])
    row = df.iloc[options.index(pick)]
    hm = data.heatmap_frame(row["heatmap"])
    halves = data.heatmap_halves(hm)
    riv, tw = arena_overlay()
    left, right = st.columns([1, 1])
    left.altair_chart(
        (tile_heatmap(hm, "count", "Plays", "d") + riv + tw).properties(
            width=300, height=533, title=f"Card placements, {pick}"
        ),
        width="content",
    )
    right.markdown(
        f"**{int(hm['count'].sum())} plays** in this epoch's evaluation games: "
        f"{halves['my_half']:.0%} on my half, {halves['enemy_half']:.0%} on the enemy half.  \n"
        "Top = enemy side, bottom = my side; the shaded band is the river (gaps are the bridges). "
        "Outlined squares are towers (solid = mine, dashed = enemy). Plays above the river are spells, "
        "or troops after a tower falls."
    )
    right.caption("Most-used tiles (the same data as the heatmap)")
    top = hm.sort_values("count", ascending=False).head(8)
    right.dataframe(
        top[["col", "row", "count", "share"]].style.format({"share": "{:.1%}"}), hide_index=True, width="stretch"
    )


# --------------------------------------------------------------------------- live play
def _start_match() -> None:
    """Launch the phone match runner in the background; its output goes to logs/launcher.log."""
    (ROOT / "logs").mkdir(exist_ok=True)
    # The child inherits the file descriptor, so the parent can close its handle right away.
    with (ROOT / "logs" / "launcher.log").open("a") as log:
        subprocess.Popen(
            [sys.executable, "-u", "-m", "live.launcher"],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


@st.fragment(run_every=LIVE_REFRESH_S)
def render_live_view() -> None:
    """Render live phone status, controls, placement map, and decision log."""
    st.header("Live phone view")
    names = card_names()
    b1, b2, b3 = st.columns([1, 1, 4])
    if b1.button("Start match", type="primary", help="Opens Clash Royale and starts a Training Camp match"):
        _start_match()
        st.toast("Starting a training match on the phone")
    if b2.button("Stop agent", help="Stops the agent; the game itself keeps running"):
        data.LIVE_STOP.touch()
        st.toast("Agent stopping")
    status = data.read_json(data.LAUNCH_STATUS)
    if status and {"ts", "msg", "state"} <= set(status):
        line = f"Start match: {status['msg']} ({data.live_state_age(status):.0f} s ago)"
        {"error": b3.error, "in_battle": b3.success}.get(status["state"], b3.info)(line)
    else:
        b3.caption("Start match only opens Training Camp. It never presses Battle once multiplayer is unlocked.")

    state = data.read_json(data.LIVE_STATE)
    if not state or not data.LIVE_FRAME.exists():
        st.info("No live feed. Start one with `python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run`.")
        return
    age = data.live_state_age(state)
    if age > data.LIVE_STALE_S:
        st.warning(f"Live feed stopped {age:.0f} s ago; showing the last frame and decision.")
    stream = data.safe_stream_url(state.get("stream")) if age <= data.LIVE_STALE_S else None
    pid = html.escape(str(state.get("pid", "")))

    left, mid, right = st.columns([0.9, 1.2, 0.9])
    with left:
        if stream:
            # An <img> on the agent's MJPEG stream keeps playing without Streamlit redrawing it.
            st.markdown(
                f'<img src="{stream}/phone?pid={pid}" width="330" height="754" '
                'style="border-radius:8px;object-fit:contain;background:#000" '
                'alt="Live phone screen with the agent\'s detections drawn on it">',
                unsafe_allow_html=True,
            )
        else:
            st.image(data.LIVE_FRAME.read_bytes(), width=330, caption="Last captured phone screen")
        st.caption(
            "What the agent reads: hand, elixir and tower HP. Yellow rings mark enemy troops it has "
            "detected; the yellow box and arrow are its intended play."
        )
    with mid:
        render_live_decision(state, names)
    with right:
        render_live_map(state, names, stream, pid)


def render_live_decision(state: dict, names: dict[str, str]) -> None:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mode", str(state.get("mode", "?")) + (" (paused)" if state.get("paused") else ""))
    m2.metric("Loop time", f"{state.get('latency_ms', {}).get('total', 0):.0f} ms")
    m3.metric("Elixir read", f"{state.get('elixir', 0):.1f}")
    m4.metric("Enemies seen", f"{state.get('units', 0)}" if state.get("in_battle") else "no battle")
    st.markdown(f"**Model decision:** {html.escape(data.decision_text(state, names))}")
    hand = state.get("hand") or [None] * 4
    probs = state.get("probs") or [1, 0, 0, 0, 0]
    chosen = 0 if not state.get("action") else 1 + (state["action"] - 1) // data.TILES
    options = ["Wait"] + [f"Slot {i + 1}: {data.card_name(c, names)}" for i, c in enumerate(hand)]
    table = pd.DataFrame(
        {
            "Option": options,
            "Probability": probs,
            "Chosen": ["yes" if i == chosen else "" for i in range(len(options))],
        }
    )
    st.caption("Decision probabilities (play-or-wait is near-greedy, so values are usually near 0% or 100%)")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Probability": st.column_config.ProgressColumn("Probability", format="percent", min_value=0, max_value=1)
        },
    )
    towers = state.get("towers", {})
    info = pd.DataFrame(
        {
            "Read from screen": ["Hand", "Next card (inferred)", "My towers L / R / King", "Enemy towers L / R / King"],
            "Value": [
                ", ".join(data.card_name(c, names) for c in hand),
                data.card_name(state.get("next_card"), names),
                " / ".join(f"{v:.0%}" for v in towers.get("my", [])),
                " / ".join(f"{v:.0%}" for v in towers.get("enemy", [])),
            ],
        }
    )
    st.dataframe(info, hide_index=True, width="stretch")


def render_live_map(state: dict, names: dict[str, str], stream: str | None, pid: str) -> None:
    tile_probs = state.get("tile_probs")
    label = data.card_name(state.get("tile_card"), names)
    st.markdown(f"**Where it would place {label}**" if tile_probs is not None else "**Placement map**")
    if stream:
        st.markdown(
            f'<img src="{stream}/map?pid={pid}" width="252" height="448" style="border-radius:6px" '
            'alt="Placement probability map for the card the agent wants to play">',
            unsafe_allow_html=True,
        )
    elif tile_probs is not None and len(tile_probs) == data.TILES:
        tdf = pd.DataFrame(
            [(i % data.COLS, i // data.COLS, v) for i, v in enumerate(tile_probs)], columns=["col", "row", "prob"]
        )
        riv, tw = arena_overlay()
        st.altair_chart(
            (tile_heatmap(tdf, "prob", "Tile probability", ".0%") + riv + tw).properties(width=250, height=444),
            width="content",
        )
    else:
        st.caption("No placement map: the model has no card it wants to play.")
        return
    if state.get("tile_best"):
        col, row = state["tile_best"]
        st.caption(
            f"Most likely tile: column {col}, row {row} ({state.get('tile_max', 0):.0%}). Top = enemy side; "
            "darker blue = more likely; red dots are enemy troops the agent sees."
        )


def render_live_log(live: list[dict]) -> None:
    st.header("Live play log")
    ldf = data.latency_frame(live)
    if ldf.empty:
        st.info("No live data yet: run `python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run`.")
        return
    acts = ldf[(ldf["action"] > 0) & ldf["skip"].isna()] if "skip" in ldf else ldf[ldf["action"] > 0]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Median latency", f"{ldf['total_ms'].median():.0f} ms")
    a2.metric("p95 latency", f"{ldf['total_ms'].quantile(0.95):.0f} ms")
    a3.metric("Actions (window)", f"{len(acts)}")
    a4.metric("Mode", "dry-run" if bool(ldf.iloc[-1].get("dry_run")) else "LIVE")
    chart = (
        alt.Chart(ldf.tail(300))
        .mark_line(strokeWidth=2, color="#1f6fd1")
        .encode(
            x=alt.X("i:Q", title="Decision #"),
            y=alt.Y("total_ms:Q", title="End-to-end latency (ms)"),
            tooltip=[alt.Tooltip("i:Q", title="#"), alt.Tooltip("total_ms:Q", format=".0f", title="ms")],
        )
        .properties(height=220, title="End-to-end latency per decision")
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Median latency by stage (ms)")
    st.dataframe(data.stage_latency(ldf).style.format("{:.0f}"), hide_index=True)
    shown = [
        c for c in ("battle_t", "card", "tile", "p_play", "tile_conf", "elixir", "tapped", "total_ms") if c in acts
    ]
    st.caption("Last 15 actions")
    st.dataframe(acts.tail(15).iloc[::-1][shown], hide_index=True, width="stretch")


# --------------------------------------------------------------------------- page
def main() -> None:
    st.title("CR Agent: a Clash Royale agent trained from random weights")
    st.caption(
        "847,619-parameter Transformer policy. Random init, then imitation of the simulator's bot, "
        "then PPO and self-play. No pre-trained weights and no external AI APIs."
    )
    training = data.training_frame(read_jsonl_cached(data.METRICS))
    render_final_results()
    st.divider()
    render_training(training)
    render_heatmap(training)
    st.divider()
    render_live_view()
    st.divider()
    render_live_log(read_jsonl_cached(data.LIVE))


main()
