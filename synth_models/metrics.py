# -*- coding: utf-8 -*-
"""
Created on Sun Jun  8 17:33:44 2025

@author: Glenn
"""

import os
import math
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from scipy.fft import rfft
import librosa


# Small helper
def ensure_array(x):
    return np.asarray(x, dtype=np.float32)


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10**(m / 2595.0) - 1.0)


def create_mel_filterbank(n_fft, sr, n_mels=64, fmin=0.0, fmax=None):
    if fmax is None:
        fmax = sr / 2

    # Mel scale
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    # Convert to FFT bin indices
    bin_indices = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)

    for i in range(n_mels):
        left = bin_indices[i]
        center = bin_indices[i + 1]
        right = bin_indices[i + 2]

        if center == left:
            center += 1
        if right == center:
            right += 1

        # Rising slope
        for j in range(left, center):
            filterbank[i, j] = (j - left) / (center - left + 1e-8)

        # Falling slope
        for j in range(center, right):
            filterbank[i, j] = (right - j) / (right - center + 1e-8)

    return filterbank


def compute_log_mel_spectrogram_librosa(
    x: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 64,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Compute a log-mel power spectrogram using librosa.

    Returns an array of shape (frames, n_mels).
    """
    x = ensure_array(x).astype(np.float32, copy=False)

    mel = librosa.feature.melspectrogram(
        y=x,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
        center=False,
    )

    return np.log(mel.T + eps).astype(np.float32)


# DEPRECATED: use log_mel_spectrogram_librosa
def compute_log_mel_spectrogram(
    x: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 64,
    eps: float = 1e-8
) -> np.ndarray:
    """
    Compute log-mel spectrogram (frames x n_mels).

    Returns:
        np.ndarray of shape (frames, n_mels)
    """
    x = ensure_array(x)

    n = len(x)
    if n < n_fft:
        pad = np.zeros(n_fft - n, dtype=np.float32)
        x = np.concatenate([x, pad])
        n = len(x)

    # Precompute mel filterbank
    mel_fb = create_mel_filterbank(n_fft, sr, n_mels=n_mels)

    hop = hop_length
    frames = 1 + (n - n_fft) // hop

    mel_specs = []

    for i in range(frames):
        start = i * hop
        frame = x[start:start + n_fft] * np.hanning(n_fft)

        spectrum = np.abs(rfft(frame))  # (n_fft//2 + 1)

        mel = mel_fb @ spectrum  # (n_mels,)
        mel_specs.append(np.log(mel + eps))

    return np.vstack(mel_specs)  # (frames, n_mels)


# DEPRECATED: use log_mel_spectrogram_librosa
def compute_log_magnitude_spectrogram(x: np.ndarray, sr: int, n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    Compute magnitude spectrogram averaged over time and return frames x bins (magnitude).
    Uses rFFT and simple framing. Not spectrogram-optimized but stable and dependency-free.
    Returns magnitude spectrogram (frames, bins).
    """
    x = ensure_array(x)
    n = len(x)
    if n < n_fft:
        pad = np.zeros(n_fft - n, dtype=np.float32)
        x = np.concatenate([x, pad])
        n = len(x)
    hop = hop_length
    frames = 1 + (n - n_fft) // hop
    mags = []
    for i in range(frames):
        start = i * hop
        frame = x[start:start + n_fft] * np.hanning(n_fft)
        X = np.abs(rfft(frame))
        mags.append(X)
    return np.vstack(mags)  # frames x bins

def cosine_distance_between_embeddings(E1, E2):
    """
    Compute cosine distances between two sets of embeddings.

    Parameters:
        E1, E2 (np.ndarray): Arrays of shape (n_samples, embedding_dim)

    Returns:
        np.ndarray of shape (n_samples,): Cosine distances
    """
    E1_norm = E1 / np.linalg.norm(E1, axis=1, keepdims=True)
    E2_norm = E2 / np.linalg.norm(E2, axis=1, keepdims=True)
    cosine_similarity = np.sum(E1_norm * E2_norm, axis=1)
    return 1 - cosine_similarity


def embedding_distance_from_patches(Y_true, Y_pred, patch_to_embedding_model):
    """
    Compute cosine distances between predicted and true embeddings derived from patch parameters.
    """
    E_true = patch_to_embedding_model.predict(Y_true, verbose=0)
    E_pred = patch_to_embedding_model.predict(Y_pred, verbose=0)
    return cosine_distance_between_embeddings(E_true, E_pred)


def embedding_distance_from_true_embeddings(true_embeddings, predicted_patches, patch_to_embedding_model):
    predicted_embeddings = patch_to_embedding_model.predict(predicted_patches, verbose=0)
    return cosine_distance_between_embeddings(true_embeddings, predicted_embeddings)


def mean_embedding_distance_from_true_embeddings(true_embeddings, predicted_patches, patch_to_embedding_model):
    return np.mean(embedding_distance_from_true_embeddings(true_embeddings, predicted_patches, patch_to_embedding_model))


def parameter_mse(Y_true, Y_pred):
    """
    Compute mean squared error per sample between predicted and true patch parameters.

    Parameters:
        Y_true: np.ndarray of shape (n_samples, n_parameters)
        Y_pred: np.ndarray of shape (n_samples, n_parameters)

    Returns:
        mse_per_sample: np.ndarray of shape (n_samples,)
    """
    squared_error = (Y_true - Y_pred) ** 2
    mse_per_sample = np.mean(squared_error, axis=1)
    return mse_per_sample


def mean_parameter_mse(Y_true, Y_pred):
    """
    Compute mean parameter MSE across all samples.

    Parameters:
        Y_true: np.ndarray of shape (n_samples, n_parameters)
        Y_pred: np.ndarray of shape (n_samples, n_parameters)

    Returns:
        mean_mse: float
    """
    return np.mean(parameter_mse(Y_true, Y_pred))


def baseline_mean_parameter_mse(Y_true, Y_train):

    return np.mean(parameter_mse(Y_true, Y_train.mean(axis=0)))


def parameter_error_summary(Y_true, Y_pred, param_names):
    summary = pd.DataFrame({
        "mean_abs_error": np.abs(Y_true - Y_pred).mean(axis=0),
        "median_abs_error": np.median(np.abs(Y_true - Y_pred), axis=0),
        "r2": [r2_score(Y_true[:, i], Y_pred[:, i]) for i in range(len(param_names))],
        "corr": [np.corrcoef(Y_true[:, i], Y_pred[:, i])[0, 1] for i in range(len(param_names))]
    }, index=param_names).sort_values("median_abs_error", ascending=False)

    return summary


def parameter_error_plot(Y_true, Y_pred, param_names, metric='mean'):
    if not metric in ['mean', 'median', 'r2', 'corr']:
        os.exit('Unknown metric:', metric)
        
    error_summary = parameter_error_summary(Y_true, Y_pred, param_names)  
    plt.figure(figsize=(6,6))
    if metric == 'mean':
        error_summary['mean_abs_error'].sort_values(ascending=False).plot.barh(title='Mean prediction error by parameter (lower is better)')
    elif metric == 'median':
        error_summary['median_abs_error'].sort_values(ascending=False).plot.barh(title='Median prediction error by parameter (lower is better)')
    elif metric == 'r2':
        error_summary['r2'].sort_values().plot.barh(title='R^2 by parameter (higher is better)')
    else:
        error_summary['corr'].sort_values().plot.barh(title='Parameter-wise correlation (higher is better)')
    plt.show()        


def predicted_actuals_plot(Y_true, Y_pred):
    """ Plot all actual parameter values against all true parameter values.
    Both Y_true and Y_pred should have shape (num_instances, num_parameters).
    """
    
    plt.figure(figsize=(6, 4))
    plt.plot(Y_true.flatten(), Y_pred.flatten(), '.', alpha=0.4, ms=3)
    plt.xlabel("True Parameter Value")
    plt.ylabel("Predicted Value")
    plt.title("Embedding → Parameters Prediction Scatter")
    plt.xlim(0, 1)
    plt.ylim(-0.1, 1.1)
    plt.show()   
    

def plot_actual_vs_predicted(Y_true, Y_pred, param_names, figsize=(13, 14), fix_limits=True):
    """
    Plot actual vs. predicted values for each parameter in a grid of subplots.

    Parameters:
        Y_true (np.ndarray): True parameter values (n_samples x n_params)
        Y_pred (np.ndarray): Predicted parameter values (same shape as Y_true)
        param_names (list): List of parameter names corresponding to columns
        figsize (tuple): Size of the full figure
        fix_limits (bool): Whether to fix the axis limits to [0, 1]
    """
    num_params = len(param_names)
    cols = min(4, num_params)
    rows = math.ceil(num_params / cols)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=True, sharey=True)
    axes = axes.flatten()

    for i in range(rows * cols):
        ax = axes[i]
        if i < num_params:
            ax.scatter(Y_true[:, i], Y_pred[:, i], alpha=0.5, s=8)
            ax.set_title(param_names[i])
            ax.set_ylabel('predicted')
            ax.set_xlabel('actual')
            if fix_limits:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
            ax.axline((0, 0), slope=1, linestyle='--', color='r', linewidth=1)
        else:
            ax.axis('off')  # Hide unused subplots

    fig.suptitle("Actual vs. Predicted Parameter Values", fontsize=16)
    plt.tight_layout()
    plt.show()
    
    
