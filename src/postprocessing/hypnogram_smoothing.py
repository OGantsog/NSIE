'''
Implement
Majority vote smoothing (sliding window)
Optional:
HMM smoothing (states = sleep stages)
Kalman-style temporal consistency
'''

"""
Hypnogram Smoothing Module
Implements various smoothing techniques for sleep stage predictions to ensure
temporal consistency and reduce isolated misclassifications.
"""

import numpy as np
from typing import Optional, Union, List
from scipy import stats
from collections import Counter
import warnings


class HypnogramSmoother:
    """
    A comprehensive hypnogram smoothing class that implements:
    - Majority vote smoothing (sliding window)
    - HMM-based smoothing
    - Temporal consistency smoothing
    """
    
    # Standard sleep stage mapping
    SLEEP_STAGES = {
        'Wake': 0,
        'N1': 1,
        'N2': 2,
        'N3': 3,
        'REM': 4
    }
    
    def __init__(self, epoch_length: float = 30.0):
        """
        Initialize the hypnogram smoother.
        
        Parameters
        ----------
        epoch_length : float, optional
            Length of each epoch in seconds (default: 30.0)
        """
        self.epoch_length = epoch_length
        
    def majority_vote_smooth(
        self,
        hypnogram: np.ndarray,
        window_size: int = 3,
        min_agreement: Optional[float] = None
    ) -> np.ndarray:
        """
        Apply majority vote smoothing using a sliding window.
        
        Parameters
        ----------
        hypnogram : np.ndarray
            Array of sleep stage predictions (1D array of stage indices)
        window_size : int, optional
            Size of the sliding window (must be odd, default: 3)
        min_agreement : float, optional
            Minimum fraction of votes required to change a prediction (0-1).
            If None, simple majority is used (default: None)
        
        Returns
        -------
        np.ndarray
            Smoothed hypnogram
        """
        if window_size % 2 == 0:
            raise ValueError("window_size must be odd")
        
        if window_size < 3:
            return hypnogram.copy()
        
        smoothed = hypnogram.copy()
        half_window = window_size // 2
        n_epochs = len(hypnogram)
        
        for i in range(n_epochs):
            # Define window boundaries
            start = max(0, i - half_window)
            end = min(n_epochs, i + half_window + 1)
            
            # Get window values
            window = hypnogram[start:end]
            
            # Count votes
            counts = Counter(window)
            most_common_stage, vote_count = counts.most_common(1)[0]
            
            # Apply minimum agreement threshold if specified
            if min_agreement is not None:
                agreement_ratio = vote_count / len(window)
                if agreement_ratio >= min_agreement:
                    smoothed[i] = most_common_stage
            else:
                # Simple majority vote
                smoothed[i] = most_common_stage
        
        return smoothed
    
    def hmm_smooth(
        self,
        hypnogram: np.ndarray,
        transition_matrix: Optional[np.ndarray] = None,
        emission_confidence: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply HMM-based smoothing using Viterbi algorithm.
        
        Parameters
        ----------
        hypnogram : np.ndarray
            Array of sleep stage predictions
        transition_matrix : np.ndarray, optional
            State transition probability matrix (n_states x n_states).
            If None, uses default physiological transitions.
        emission_confidence : np.ndarray, optional
            Confidence scores for each prediction (n_epochs x n_states).
            If None, assumes uniform confidence.
        
        Returns
        -------
        np.ndarray
            Smoothed hypnogram using Viterbi decoding
        """
        n_states = len(self.SLEEP_STAGES)
        n_epochs = len(hypnogram)
        
        # Use default transition matrix if not provided
        if transition_matrix is None:
            transition_matrix = self._get_default_transition_matrix()
        
        # Validate transition matrix
        if transition_matrix.shape != (n_states, n_states):
            raise ValueError(f"Transition matrix must be {n_states}x{n_states}")
        
        # Create emission probabilities
        if emission_confidence is None:
            # Convert predictions to one-hot encoded emission probabilities
            emission_probs = np.zeros((n_epochs, n_states))
            for i, stage in enumerate(hypnogram):
                if not 0 <= int(stage) < n_states:
                    # Unscored epoch (e.g. -1): uninformative emission
                    emission_probs[i, :] = 1.0 / n_states
                    continue
                emission_probs[i, int(stage)] = 0.9  # High confidence
                # Distribute remaining probability
                remaining = 0.1 / (n_states - 1)
                for j in range(n_states):
                    if j != int(stage):
                        emission_probs[i, j] = remaining
        else:
            emission_probs = emission_confidence
        
        # Viterbi algorithm
        smoothed = self._viterbi(emission_probs, transition_matrix)
        
        return smoothed
    
    def _viterbi(
        self,
        emission_probs: np.ndarray,
        transition_matrix: np.ndarray
    ) -> np.ndarray:
        """
        Viterbi algorithm for HMM decoding.
        
        Parameters
        ----------
        emission_probs : np.ndarray
            Emission probabilities (n_epochs x n_states)
        transition_matrix : np.ndarray
            Transition probability matrix (n_states x n_states)
        
        Returns
        -------
        np.ndarray
            Most likely state sequence
        """
        n_epochs, n_states = emission_probs.shape
        
        # Add small epsilon to avoid log(0)
        eps = 1e-10
        log_emission = np.log(emission_probs + eps)
        log_transition = np.log(transition_matrix + eps)
        
        # Initialize
        viterbi = np.zeros((n_epochs, n_states))
        backpointer = np.zeros((n_epochs, n_states), dtype=int)
        
        # Initial probabilities (uniform)
        viterbi[0] = log_emission[0] + np.log(1.0 / n_states)
        
        # Forward pass
        for t in range(1, n_epochs):
            for s in range(n_states):
                # Calculate probabilities from all previous states
                trans_probs = viterbi[t-1] + log_transition[:, s]
                
                # Find most likely previous state
                backpointer[t, s] = np.argmax(trans_probs)
                viterbi[t, s] = np.max(trans_probs) + log_emission[t, s]
        
        # Backward pass (trace back)
        path = np.zeros(n_epochs, dtype=int)
        path[-1] = np.argmax(viterbi[-1])
        
        for t in range(n_epochs - 2, -1, -1):
            path[t] = backpointer[t + 1, path[t + 1]]
        
        return path
    
    def _get_default_transition_matrix(self) -> np.ndarray:
        """
        Get default transition probability matrix based on sleep physiology.
        
        Returns
        -------
        np.ndarray
            Transition probability matrix
        """
        # States: Wake(0), N1(1), N2(2), N3(3), REM(4)
        # Based on typical sleep stage transitions
        transition_matrix = np.array([
            [0.70, 0.20, 0.05, 0.00, 0.05],  # Wake -> ...
            [0.15, 0.40, 0.40, 0.00, 0.05],  # N1 -> ...
            [0.05, 0.10, 0.60, 0.20, 0.05],  # N2 -> ...
            [0.00, 0.00, 0.90, 0.10, 0.00],  # N3 -> ...
            [0.10, 0.05, 0.15, 0.00, 0.70],  # REM -> ...
        ])
        
        # Ensure rows sum to 1
        transition_matrix = transition_matrix / transition_matrix.sum(axis=1, keepdims=True)
        
        return transition_matrix
    
    def temporal_consistency_smooth(
        self,
        hypnogram: np.ndarray,
        min_duration: int = 2,
        allowed_transitions: Optional[dict] = None
    ) -> np.ndarray:
        """
        Apply temporal consistency constraints to remove unrealistic transitions.
        
        Parameters
        ----------
        hypnogram : np.ndarray
            Array of sleep stage predictions
        min_duration : int, optional
            Minimum number of consecutive epochs for a stage (default: 2)
        allowed_transitions : dict, optional
            Dictionary mapping each stage to list of allowed next stages.
            If None, uses physiologically plausible transitions.
        
        Returns
        -------
        np.ndarray
            Smoothed hypnogram
        """
        if allowed_transitions is None:
            allowed_transitions = self._get_allowed_transitions()
        
        smoothed = hypnogram.copy()
        n_epochs = len(hypnogram)
        
        # First pass: remove brief stage occurrences
        i = 0
        while i < n_epochs:
            current_stage = smoothed[i]
            
            # Count consecutive occurrences
            j = i
            while j < n_epochs and smoothed[j] == current_stage:
                j += 1
            
            duration = j - i
            
            # If duration is too short, replace with surrounding stage
            if duration < min_duration and i > 0 and j < n_epochs:
                # Use the stage before if available, otherwise after
                replacement_stage = smoothed[i - 1] if i > 0 else smoothed[j]
                smoothed[i:j] = replacement_stage
            
            i = j
        
        # Second pass: fix implausible transitions
        for i in range(1, n_epochs):
            prev_stage = int(smoothed[i - 1])
            curr_stage = int(smoothed[i])
            
            # Check if transition is allowed
            if curr_stage not in allowed_transitions.get(prev_stage, []):
                # Find most recent allowed stage
                for look_back in range(1, min(i + 1, 10)):
                    candidate = int(smoothed[i - look_back])
                    if candidate in allowed_transitions.get(prev_stage, []):
                        smoothed[i] = candidate
                        break
                else:
                    # If no good candidate, keep previous stage
                    smoothed[i] = prev_stage
        
        return smoothed
    
    def _get_allowed_transitions(self) -> dict:
        """
        Get physiologically plausible sleep stage transitions.
        
        Returns
        -------
        dict
            Dictionary of allowed transitions for each stage
        """
        # Based on sleep physiology
        allowed = {
            0: [0, 1, 4],        # Wake -> Wake, N1, REM
            1: [0, 1, 2, 4],     # N1 -> Wake, N1, N2, REM
            2: [0, 1, 2, 3, 4],  # N2 -> all stages
            3: [2, 3],           # N3 -> N2, N3 (deep sleep is stable)
            4: [0, 1, 2, 4],     # REM -> Wake, N1, N2, REM
        }
        return allowed
    
    def combined_smooth(
        self,
        hypnogram: np.ndarray,
        window_size: int = 3,
        use_hmm: bool = True,
        use_temporal: bool = True,
        transition_matrix: Optional[np.ndarray] = None,
        emission_confidence: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply multiple smoothing techniques in sequence.
        
        Parameters
        ----------
        hypnogram : np.ndarray
            Array of sleep stage predictions
        window_size : int, optional
            Window size for majority vote (default: 3)
        use_hmm : bool, optional
            Whether to apply HMM smoothing (default: True)
        use_temporal : bool, optional
            Whether to apply temporal consistency (default: True)
        transition_matrix : np.ndarray, optional
            Custom transition matrix for HMM
        emission_confidence : np.ndarray, optional
            Confidence scores for HMM
        
        Returns
        -------
        np.ndarray
            Smoothed hypnogram
        """
        smoothed = hypnogram.copy()
        
        # Step 1: Majority vote smoothing
        smoothed = self.majority_vote_smooth(smoothed, window_size=window_size)
        
        # Step 2: HMM smoothing
        if use_hmm:
            smoothed = self.hmm_smooth(
                smoothed,
                transition_matrix=transition_matrix,
                emission_confidence=emission_confidence
            )
        
        # Step 3: Temporal consistency
        if use_temporal:
            smoothed = self.temporal_consistency_smooth(smoothed)
        
        return smoothed


# Utility functions
def smooth_hypnogram(
    hypnogram: np.ndarray,
    method: str = 'combined',
    **kwargs
) -> np.ndarray:
    """
    Convenience function for hypnogram smoothing.
    
    Parameters
    ----------
    hypnogram : np.ndarray - Array of sleep stage predictions
    method : str, optional - Smoothing method: 'majority', 'hmm', 'temporal', or 'combined' (default: 'combined')
    **kwargs : dict - Additional parameters for the smoother
    
    Returns
    -------
    np.ndarray - Smoothed hypnogram
    """
    smoother = HypnogramSmoother()
    
    if method == 'majority':
        return smoother.majority_vote_smooth(hypnogram, **kwargs)
    elif method == 'hmm':
        return smoother.hmm_smooth(hypnogram, **kwargs)
    elif method == 'temporal':
        return smoother.temporal_consistency_smooth(hypnogram, **kwargs)
    elif method == 'combined':
        return smoother.combined_smooth(hypnogram, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")


def calculate_smoothing_metrics(
    original: np.ndarray,
    smoothed: np.ndarray
) -> dict:
    """
    Calculate metrics to evaluate smoothing quality.
    
    Parameters
    ----------
    original : np.ndarray
        Original hypnogram
    smoothed : np.ndarray
        Smoothed hypnogram
    
    Returns
    -------
    dict
        Dictionary containing metrics
    """
    # Count transitions
    original_transitions = np.sum(np.diff(original) != 0)
    smoothed_transitions = np.sum(np.diff(smoothed) != 0)
    
    # Agreement rate
    agreement = np.mean(original == smoothed)
    
    # Count stage changes
    n_changed = np.sum(original != smoothed)
    
    return {
        'agreement_rate': agreement,
        'n_epochs_changed': n_changed,
        'change_percentage': (n_changed / len(original)) * 100,
        'original_transitions': original_transitions,
        'smoothed_transitions': smoothed_transitions,
        'transition_reduction': original_transitions - smoothed_transitions,
        'transition_reduction_pct': ((original_transitions - smoothed_transitions) / 
                                     original_transitions * 100) if original_transitions > 0 else 0
    }


# Example usage
if __name__ == "__main__":
    # Generate synthetic hypnogram with noise
    np.random.seed(42)
    
    # Create a realistic sleep pattern
    true_hypnogram = np.concatenate([
        np.full(10, 0),   # Wake
        np.full(5, 1),    # N1
        np.full(15, 2),   # N2
        np.full(20, 3),   # N3
        np.full(15, 2),   # N2
        np.full(10, 4),   # REM
        np.full(15, 2),   # N2
        np.full(10, 0),   # Wake
    ])
    
    # Add noise (random misclassifications)
    noisy_hypnogram = true_hypnogram.copy()
    noise_indices = np.random.choice(len(noisy_hypnogram), size=15, replace=False)
    noisy_hypnogram[noise_indices] = np.random.randint(0, 5, size=15)
    
    print("Hypnogram Smoothing Demo")
    print("=" * 50)
    print(f"Total epochs: {len(noisy_hypnogram)}")
    print(f"Noisy transitions: {np.sum(np.diff(noisy_hypnogram) != 0)}")
    
    # Test different smoothing methods
    smoother = HypnogramSmoother()
    
    # 1. Majority vote
    print("\n1. Majority Vote Smoothing")
    smoothed_mv = smoother.majority_vote_smooth(noisy_hypnogram, window_size=5)
    metrics_mv = calculate_smoothing_metrics(noisy_hypnogram, smoothed_mv)
    print(f"   Agreement: {metrics_mv['agreement_rate']:.2%}")
    print(f"   Transitions reduced: {metrics_mv['transition_reduction']}")
    
    # 2. HMM smoothing
    print("\n2. HMM Smoothing")
    smoothed_hmm = smoother.hmm_smooth(noisy_hypnogram)
    metrics_hmm = calculate_smoothing_metrics(noisy_hypnogram, smoothed_hmm)
    print(f"   Agreement: {metrics_hmm['agreement_rate']:.2%}")
    print(f"   Transitions reduced: {metrics_hmm['transition_reduction']}")
    
    # 3. Temporal consistency
    print("\n3. Temporal Consistency Smoothing")
    smoothed_temp = smoother.temporal_consistency_smooth(noisy_hypnogram, min_duration=2)
    metrics_temp = calculate_smoothing_metrics(noisy_hypnogram, smoothed_temp)
    print(f"   Agreement: {metrics_temp['agreement_rate']:.2%}")
    print(f"   Transitions reduced: {metrics_temp['transition_reduction']}")
    
    # 4. Combined approach
    print("\n4. Combined Smoothing")
    smoothed_combined = smoother.combined_smooth(noisy_hypnogram, window_size=5)
    metrics_combined = calculate_smoothing_metrics(noisy_hypnogram, smoothed_combined)
    print(f"   Agreement: {metrics_combined['agreement_rate']:.2%}")
    print(f"   Transitions reduced: {metrics_combined['transition_reduction']}")
    
    print("\n" + "=" * 50)
    print("Smoothing complete!")