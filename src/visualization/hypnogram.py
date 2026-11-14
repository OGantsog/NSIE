# src/visualization/hypnogram.py

import matplotlib.pyplot as plt

def plot_raw_hypnogram(
    stages_df,
    stage_map,
    time_col="mid_min",
    stage_col="stage_code",
    ax=None,
    title="Sleep Hypnogram"
):
    """
    Plot raw sleep hypnogram for a single subject.

    Parameters
    ----------
    stages_df : pd.DataFrame - DataFrame containing sleep stages
    subject_id : int - Subject identifier
    stage_map : dict - Mapping {stage_name: stage_code}
    time_col : str - Column representing time (minutes)
    stage_col : str - Column representing numeric stage codes
    ax : matplotlib.axes.Axes or None - Axis to plot on
    title : str - Plot title
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    df = stages_df

    ax.step(
        df[time_col],
        df[stage_col],
        where="mid",
        linewidth=1.5
    )

    ax.set_yticks(list(stage_map.values()))
    ax.set_yticklabels(list(stage_map.keys()))
    ax.invert_yaxis()  # Deep sleep at bottom

    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Sleep Stage")
    ax.set_title(title)

    return ax

def stage_label_mapping():
    """
    Return mapping between numeric stage codes and names.
    """
    return {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}