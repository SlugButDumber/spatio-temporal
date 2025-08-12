import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau

# NBeats Block and Model implementation
class NBeatsBlock(nn.Module):
    def __init__(self, input_size, theta_size, horizon, n_neurons, n_layers):
        super().__init__()
        self.fc = nn.ModuleList([nn.Linear(input_size, n_neurons)])
        self.fc.extend([nn.Linear(n_neurons, n_neurons) for _ in range(n_layers - 1)])
        self.theta_layer = nn.Linear(n_neurons, theta_size)
        self.input_size = input_size
        self.theta_size = theta_size
        self.horizon = horizon

    def forward(self, x):
        for layer in self.fc:
            x = F.relu(layer(x))
        theta = self.theta_layer(x)
        backcast = theta[:, :self.input_size].view(-1, self.input_size)
        forecast = theta[:, -self.horizon:].view(-1, self.horizon)
        return backcast, forecast

class NBeats(pl.LightningModule):
    def __init__(self, input_size, horizon, n_stacks, n_blocks, n_neurons, n_layers):
        super().__init__()
        self.blocks = nn.ModuleList([
            NBeatsBlock(input_size, input_size + horizon, horizon, n_neurons, n_layers)
            for _ in range(n_stacks * n_blocks)
        ])
        self.horizon = horizon

    def forward(self, x):
        residuals = x.view(x.size(0), -1)  # Flatten the input
        forecast = torch.zeros(x.size(0), self.horizon, device=x.device)
        for block in self.blocks:
            backcast, block_forecast = block(residuals)
            residuals = residuals - backcast
            forecast = forecast + block_forecast
        return forecast

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.mse_loss(y_hat, y)
        self.log('val_loss', loss)
        return loss
    
    def on_train_epoch_end(self):
        train_loss = self.trainer.callback_metrics["train_loss"].item()
        print(f"Epoch {self.current_epoch}: Train Loss = {train_loss:.4f}")

    def on_validation_epoch_end(self):
        val_loss = self.trainer.callback_metrics["val_loss"].item()
        print(f"Epoch {self.current_epoch}: Val Loss = {val_loss:.4f}")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3, weight_decay=1e-4)  # Add weight decay
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)  # LR Scheduler
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}