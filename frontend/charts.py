"""Plotly figures shared across pages. Stage labels/colors come from the API."""

import pandas as pd
import plotly.graph_objects as go

# Top-to-bottom order of the hypnogram's y-axis (deep sleep at the bottom)
STAGE_ORDER = [0, 4, 1, 2, 3]  # W, REM, N1, N2, N3


def stage_label(analysis, code):
    return analysis["stages"][str(code)]["label"]


def stage_color(analysis, code):
    return analysis["stages"][str(code)]["color"]


def epoch_times(analysis, n_epochs):
    """Clock time of each epoch in the analysis window (epoch index if unknown)."""
    start = analysis["analysis_window"]["start_time"]
    if start is None:
        return list(range(n_epochs))
    epoch_sec = analysis["hypnogram"]["epoch_sec"]
    return pd.to_datetime(start) + pd.to_timedelta([i * epoch_sec for i in range(n_epochs)], unit="s")


def hypnogram_figure(analysis, stages, name="Hypnogram", height=320, show_markers=True):
    """Step-plot hypnogram with W at the top and N3 at the bottom."""
    times = epoch_times(analysis, len(stages))
    y = [STAGE_ORDER.index(s) if s in STAGE_ORDER else None for s in stages]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=y, mode="lines", line_shape="hv",
        line=dict(color="#555555", width=1.2), name=name, hoverinfo="skip",
    ))
    if show_markers:
        for code in STAGE_ORDER:
            idx = [i for i, s in enumerate(stages) if s == code]
            if not idx:
                continue
            fig.add_trace(go.Scatter(
                x=[times[i] for i in idx], y=[STAGE_ORDER.index(code)] * len(idx),
                mode="markers", marker=dict(color=stage_color(analysis, code), size=4),
                name=stage_label(analysis, code),
                hovertemplate="%{x}<br>" + stage_label(analysis, code) + "<extra></extra>",
            ))
    _stage_axis(fig, analysis, height)
    return fig


def raw_vs_smoothed_figure(analysis):
    hyp = analysis["hypnogram"]
    times = epoch_times(analysis, len(hyp["raw"]))

    def to_y(stages):
        return [STAGE_ORDER.index(s) if s in STAGE_ORDER else None for s in stages]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=to_y(hyp["raw"]), mode="lines", line_shape="hv",
        line=dict(color="#9E9E9E", width=1), name="Expert-scored (raw)",
    ))
    fig.add_trace(go.Scatter(
        x=times, y=to_y(hyp["smoothed"]), mode="lines", line_shape="hv",
        line=dict(color="#1f77b4", width=2), name="HMM-smoothed",
    ))
    _stage_axis(fig, analysis, 360)
    return fig


def add_cycle_bands(fig, analysis, cycles):
    times = epoch_times(analysis, analysis["analysis_window"]["n_epochs"] + 1)
    for c in cycles:
        fig.add_vrect(
            x0=times[c["start_epoch"]], x1=times[c["end_epoch"] + 1],
            fillcolor="#FF69B4" if c["cycle_id"] % 2 else "#4682B4", opacity=0.12,
            line_width=0, annotation_text=f"C{c['cycle_id']}", annotation_position="top left",
        )
    return fig


def stage_distribution_figure(analysis):
    dist = analysis["overview"]["stage_distribution"]
    codes = [c for c in (1, 2, 3, 4) if str(c) in dist]
    fig = go.Figure(go.Bar(
        x=[stage_label(analysis, c) for c in codes],
        y=[dist[str(c)] * 100 for c in codes],
        marker_color=[stage_color(analysis, c) for c in codes],
        text=[f"{dist[str(c)] * 100:.1f}%" for c in codes], textposition="outside",
        hovertemplate="%{x}: %{y:.1f}% of total sleep<extra></extra>",
    ))
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="% of total sleep time", xaxis_title="Stage",
        yaxis_range=[0, max([dist[str(c)] * 100 for c in codes], default=0) * 1.2],
    )
    return fig


def transition_heatmap(analysis):
    T = analysis["hypnogram"]["transition_matrix"]
    labels = [stage_label(analysis, c) for c in range(len(T))]
    fig = go.Figure(go.Heatmap(
        z=T, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues",
        text=[[f"{v:.2f}" for v in row] for row in T], texttemplate="%{text}",
        hovertemplate="%{y} → %{x}: %{z:.3f}<extra></extra>",
        colorbar=dict(title="P"),
    ))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="To stage", yaxis_title="From stage", yaxis_autorange="reversed",
    )
    return fig


def _stage_axis(fig, analysis, height):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        yaxis=dict(
            tickmode="array", tickvals=list(range(len(STAGE_ORDER))),
            ticktext=[stage_label(analysis, c) for c in STAGE_ORDER],
            autorange="reversed", title="Stage",
        ),
        xaxis_title="Clock time" if analysis["analysis_window"]["start_time"] else "Epoch",
        legend=dict(orientation="h", y=-0.25),
    )


def overlay_figure(analysis, series, height=360):
    """Several hypnograms on one stage axis. series: [(name, stages, color, width), ...]."""
    times = epoch_times(analysis, len(series[0][1]))
    fig = go.Figure()
    for name, stages, color, width in series:
        y = [STAGE_ORDER.index(s) if s in STAGE_ORDER else None for s in stages]
        fig.add_trace(go.Scatter(x=times, y=y, mode="lines", line_shape="hv",
                                 line=dict(color=color, width=width), name=name))
    _stage_axis(fig, analysis, height)
    return fig


def confidence_figure(analysis, confidence, threshold, height=170):
    """Model confidence (highest stage probability) per epoch."""
    times = epoch_times(analysis, len(confidence))
    fig = go.Figure(go.Scatter(
        x=times, y=confidence, mode="lines", line=dict(color="#1f77b4", width=1),
        fill="tozeroy", fillcolor="rgba(31,119,180,0.15)", name="Confidence",
        hovertemplate="%{x}<br>confidence %{y:.2f}<extra></extra>",
    ))
    fig.add_hline(y=threshold, line_dash="dot", line_color="#d62728",
                  annotation_text=f"low confidence < {threshold:.1f}", annotation_position="bottom right")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 1], title="P(stage)"),
                      xaxis_title="Clock time" if analysis["analysis_window"]["start_time"] else "Epoch",
                      showlegend=False)
    return fig


def stage_minutes_figure(analysis, predicted_minutes, expert_minutes=None, height=300):
    codes = [0, 1, 2, 3, 4]
    labels = [stage_label(analysis, c) for c in codes]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=[predicted_minutes[str(c)] for c in codes], name="Predicted",
        marker_color=[stage_color(analysis, c) for c in codes],
        hovertemplate="%{x}: %{y:.0f} min<extra>Predicted</extra>",
    ))
    if expert_minutes:
        fig.add_trace(go.Bar(
            x=labels, y=[expert_minutes[str(c)] for c in codes], name="Expert",
            marker_color="#9E9E9E", hovertemplate="%{x}: %{y:.0f} min<extra>Expert</extra>",
        ))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), barmode="group",
                      yaxis_title="Minutes in window", xaxis_title="Stage",
                      legend=dict(orientation="h", y=-0.25), showlegend=bool(expert_minutes))
    return fig


def confusion_figure(analysis, cm, height=360):
    """Row-normalized confusion matrix (rows = expert, columns = predicted)."""
    import numpy as np

    cm = np.asarray(cm, dtype=float)
    rows = cm.sum(1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    labels = [stage_label(analysis, c) for c in range(len(cm))]
    fig = go.Figure(go.Heatmap(
        z=norm, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues",
        text=[[f"{v:.0%}<br>({int(n)})" for v, n in zip(r, rn)] for r, rn in zip(norm, cm)],
        texttemplate="%{text}", hovertemplate="expert %{y} → predicted %{x}: %{z:.1%}<extra></extra>",
        colorbar=dict(title="Share"),
    ))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Predicted stage", yaxis_title="Expert stage", yaxis_autorange="reversed")
    return fig


def _stage_spans(stages):
    """[(stage, first_epoch, last_epoch_exclusive), ...] for runs of equal stages."""
    spans, start = [], 0
    for i in range(1, len(stages) + 1):
        if i == len(stages) or stages[i] != stages[start]:
            spans.append((stages[start], start, i))
            start = i
    return spans


def raw_signal_figure(analysis, signal, stages, first_epoch):
    """
    Stacked raw traces with the expert stage of each 30 s epoch as a
    colored background (as in notebooks/01_raw_data_exploration.ipynb).
    stages: expert labels of the epochs covered, starting at first_epoch
    (recording epoch index).
    """
    from plotly.subplots import make_subplots

    epoch_sec = analysis["hypnogram"]["epoch_sec"]
    rec_start = analysis["recording"]["recording_start"]

    def to_x(seconds):
        if rec_start is None:
            return seconds
        return pd.to_datetime(rec_start) + pd.to_timedelta(seconds, unit="s")

    chans = signal["channels"]
    fig = make_subplots(rows=len(chans), cols=1, shared_xaxes=True, vertical_spacing=0.03)
    for row, ch in enumerate(chans, start=1):
        fig.add_trace(go.Scattergl(
            x=to_x(pd.Series(ch["times"])), y=ch["values"], mode="lines",
            line=dict(color="#424242", width=0.7), name=ch["name"], showlegend=False,
            hovertemplate="%{x}<br>%{y:.1f} µV<extra>" + ch["name"] + "</extra>",
        ), row=row, col=1)
        fig.update_yaxes(title_text=f"{ch['name']}<br>(µV)", title_font_size=11, row=row, col=1)

    for code, a, b in _stage_spans(stages):
        fig.add_vrect(
            x0=to_x((first_epoch + a) * epoch_sec), x1=to_x((first_epoch + b) * epoch_sec),
            fillcolor=stage_color(analysis, code), opacity=0.25, line_width=0,
            layer="below", row="all", col=1,
        )
    # Legend entries for the stage colors
    for code in sorted(set(stages)):
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=stage_label(analysis, code),
            marker=dict(symbol="square", size=12, color=stage_color(analysis, code), opacity=0.5),
        ), row=1, col=1)

    window_end = signal["start_sec"] + signal["duration_sec"]
    fig.update_xaxes(range=[to_x(signal["start_sec"]), to_x(window_end)])
    fig.update_xaxes(title_text="Clock time" if rec_start else "Seconds from recording start",
                     row=len(chans), col=1)
    fig.update_layout(
        height=150 + 170 * len(chans), margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text="Expert stage"),
    )
    return fig


def window_locator_figure(analysis, start_epoch, n_epochs):
    """Compact hypnogram of the analysis window with the viewed window shaded."""
    fig = hypnogram_figure(analysis, analysis["hypnogram"]["raw"], height=170, show_markers=False)
    times = epoch_times(analysis, analysis["analysis_window"]["n_epochs"] + 1)
    end = min(start_epoch + n_epochs, len(times) - 1)
    fig.add_vrect(x0=times[start_epoch], x1=times[end], fillcolor="#d62728",
                  opacity=0.35, line_width=1, line_color="#d62728")
    fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title=None)
    return fig
