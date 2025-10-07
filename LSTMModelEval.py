import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler

# --- Step 1: Download historical stock data
tickers = ['AMZN']
start_date = "2025-01-01"
end_date = "2025-07-17"

features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'EMA10', 'RSI', 'MACD', 'MACD_signal']
window_size = 30
num_features = 11
predict_days = 7

learning_rate = 1e-4
batch_size = 64
epochs = 1000

X = []
Y = []

for ticker in tickers:
    df = yf.download(ticker, start = start_date, end = end_date)

    df['Close_raw'] = df['Close']

    # 1. Moving Averages
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()

    # 2. Exponential Moving Average
    df['EMA10'] = df['Close'].ewm(span=10, adjust=False).mean()

    # 3. Relative Strength Index (RSI)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # 4. MACD
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Drop rows with NaNs from rolling indicators
    df.dropna(inplace=True)

    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])


    print(len(df) - window_size - predict_days)
    for i in range(len(df) - window_size - predict_days):
        window = df[features].iloc[i : i + window_size].to_numpy()

        next_day_close = df['Close_raw'].iloc[i + window_size + predict_days]
        current_day_close = df['Close_raw'].iloc[i + window_size - 1]
        
        threshold = 0.005  # 0.5%
        pct_change = (next_day_close - current_day_close) / current_day_close
        if pct_change > threshold:
            label = 1
        elif pct_change < -threshold:
            label = 0
        else:
            continue  # skip if change is too small
        X.append(window)
        Y.append(label)
    
# Convert to tensors
X_test_tensor = torch.tensor(np.array(X), dtype = torch.float32)
Y_test_tensor = torch.tensor(np.array(Y), dtype = torch.float32)


# Create Dataset and DataLoader
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)
test_dataloader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")

class StockPredicter(nn.Module):
    def __init__(self, input_size = num_features, hidden_size = 256, num_layers = 2):
        super().__init__()
        self.flatten = nn.Flatten()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
            )

    def forward(self, x):
        # x: [batch_size, seq_len, input_size]
        lstm_out, _ = self.lstm(x)               # lstm_out: [batch_size, seq_len, hidden_size]
        last_time_step = lstm_out[:, -1, :]      # Take output from last time step
        out = self.dropout(last_time_step)
        out = self.fc(out)                       # Output shape: [batch_size, 1]
        return out
    
model = StockPredicter()
model.to(device)
model.load_state_dict(torch.load("LSTM_Models/lstm_stock_predictor_65_59.44784553802684%_56.49717514124294%.pth"))

pos_weight = torch.tensor([(len(Y) - sum(Y)) / sum(Y)])
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

test_losses = []

test_correct = test_total = 0

model.eval()
running_loss = 0.0
with torch.no_grad():
    for x, y in tqdm(test_dataloader, desc='Test loop'):
        # Move inputs and labels to the device
        x, y = x.to(device), y.to(device)
        outputs = model(x)

        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).long().view(-1)
        test_correct += (preds == y.view(-1).long()).sum().item()
        test_total += y.view(-1).long().size(0)

        y = y.view(-1, 1).float()
        loss = loss_fn(outputs, y)
        running_loss += loss.item() * y.size(0)
test_loss = running_loss / len(test_dataloader.dataset)
test_losses.append(test_loss)
print(f"Test loss: {test_loss}")
print(f"Test accuracy: {100*test_correct/test_total}%")
print("Probs min/max:", probs.min().item(), probs.max().item())