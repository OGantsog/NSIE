# src/visualization/signals.py

import matplotlib.pyplot as plt

def plot_raw_signal_with_stages(
    raw,
    annotations,
    channel,
    start,
    duration,
    stage_colors,
    ax=None,
    title=None
):
    """
    Plot raw EEG channel with sleep stage overlays.

    Parameters
    ----------
    raw : mne.io.Raw - Raw PSG data
    annotations : mne.Annotations - Sleep stage annotations
    channel : str - Channel name to plot
    start : float - Start time in seconds
    duration : float - Duration in seconds
    stage_colors : dict - Mapping from annotation description to color
    ax : matplotlib.axes.Axes or None
    title : str or None
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(15, 3))

    # Pick channel
    raw_pick = raw.copy().pick([channel])
    sfreq = raw_pick.info["sfreq"]

    start_samp = int(start * sfreq)
    stop_samp = int((start + duration) * sfreq)

    data, times = raw_pick[:, start_samp:stop_samp]
    data = data[0] * 1e6  # V → µV
    #times = times + start

    # Plot signal
    ax.plot(times, data, color="gray", linewidth=0.5)

    # Overlay sleep stages
    for onset, dur, desc in zip(annotations.onset, annotations.duration, annotations.description):
        if desc not in stage_colors:
            continue
        
        left = max(onset, start)
        right = min(onset+dur, start+duration)
        if left < right:
            ax.axvspan(left, right, color=stage_colors[desc], alpha=0.25)

        #seg_start = max(onset, start)
        #seg_end = min(onset + dur, start + duration)
        #print(seg_start, seg_end)
        #if seg_start < seg_end:
        #    ax.axvspan(seg_start, seg_end, color=stage_colors[desc], alpha=0.25)
        #print(ax.get_xlim())


    ax.set_xlim(start, start + duration)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (µV)")

    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"{channel} with Sleep Stages")

    return ax

def add_stage_legend(ax, stage_colors):
    """
    Add sleep stage legend to axis.
    """
    handles = [
        plt.Line2D([0], [0], color=c, lw=6, alpha=0.6)
        for c in stage_colors.values()
    ]
    labels = [
        s.replace("Sleep stage ", "")
        for s in stage_colors.keys()
    ]

    ax.legend(
        handles,
        labels,
        title="Sleep Stages",
        loc="upper right",
        frameon=True
    )