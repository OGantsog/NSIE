import numpy as np

def stage_percentages(stages):
    """
    Percentage of total sleep time spent in each stage.
    Returns dict: {stage: percentage}
    """
    stages = np.asarray(stages)
    sleep_stages = stages[stages != 0]

    if len(sleep_stages) == 0:
        return {}

    percentages = {}
    for stage in np.unique(sleep_stages):
        percentages[int(stage)] = np.mean(sleep_stages == stage)

    return percentages
