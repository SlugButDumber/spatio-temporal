import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

def create_sequences(data, n_lags, horizon):
    X, y = [], []
    for i in range(len(data) - n_lags - horizon + 1):
        X.append(data[i:(i + n_lags)])
        y.append(data[i + n_lags:i + n_lags + horizon])
    return np.array(X), np.array(y)

# Evaluation and plotting with inverse scaling
def evaluate_model(model, test_loader, scaler):
    model.eval()
    predictions = []
    actuals = []
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch
            pred = model(x)
            predictions.append(pred.cpu().numpy())
            actuals.append(y.cpu().numpy())
    
    predictions = np.concatenate(predictions)
    actuals = np.concatenate(actuals)
    
    predictions = scaler.inverse_transform(predictions)
    actuals = scaler.inverse_transform(actuals)
    
    rmse = np.sqrt(((predictions - actuals) ** 2).mean())
    return predictions, actuals, rmse

def plot_running_mean_with_std(array1, array2, time_array, window_size=40):
    """
    Plots the running mean with standard deviation as a shaded region.

    Parameters:
    array1 (numpy array): First signal array.
    array2 (numpy array): Second signal array.
    window_size (int): Rolling window size for computing mean and std.
    """

    # Generate timepoints based on the length of input arrays
    time = time_array

    # Convert to DataFrame for rolling window calculations
    df = pd.DataFrame({'time': time, 'y1': array1, 'y2': array2})

    # Compute rolling mean and standard deviation
    df['y1_mean'] = df['y1'].rolling(window=window_size, center=True).mean()
    df['y1_std'] = df['y1'].rolling(window=window_size, center=True).std()
    df['y2_mean'] = df['y2'].rolling(window=window_size, center=True).mean()
    df['y2_std'] = df['y2'].rolling(window=window_size, center=True).std()

    # Plot using seaborn style
    sns.set(style="whitegrid")
    plt.figure(figsize=(18, 10))

    # First signal
    plt.plot(df['time'], df['y1_mean'], label='Predicted')
    plt.fill_between(df['time'], df['y1_mean'] - df['y1_std'], df['y1_mean'] + df['y1_std'], alpha=0.5)

    # Second signal
    plt.plot(df['time'], df['y2_mean'], label='Actual')
    plt.fill_between(df['time'], df['y2_mean'] - df['y2_std'], df['y2_mean'] + df['y2_std'], alpha=0.5)

    # Labels and legend
    plt.xlabel("Start Dates of Weeks")
    plt.ylabel("Average PM10 Concentration")
    plt.legend()
    plt.title("NBeats Model vs Actual Weekly-Mean Prediction with 40-Week Rolling Mean and Std")
    plt.show()

def idw_interpolation(lon, lat, values, target_lon, target_lat, power=2):
    """
    Perform Inverse Distance Weighting (IDW) interpolation for given coordinates and values.

    Parameters:
    lon (array): Longitudes of the known points.
    lat (array): Latitudes of the known points.
    values (array): Values at the known points.
    target_lon (float): Longitude of the target point.
    target_lat (float): Latitude of the target point.
    power (float): Power parameter for weighting (default is 2).

    Returns:
    float: Interpolated value at the target coordinates.
    """
    distances = np.sqrt((lon - target_lon) ** 2 + (lat - target_lat) ** 2)
    # Avoid division by zero
    distances[distances == 0] = 1e-10
    weights = 1 / distances ** power
    interpolated_value = np.sum(weights * values) / np.sum(weights)
    return interpolated_value