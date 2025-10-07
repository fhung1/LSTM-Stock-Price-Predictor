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
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'JPM', 'UNH']
start_date = "2015-01-01"
end_date = "2025-07-18"

features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'EMA10', 'RSI', 'MACD', 'MACD_signal']
window_size = 30
num_features = len(features)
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


    for i in range(len(df) - window_size - predict_days):
        window = df[features].iloc[i : i + window_size].to_numpy()

        next_day_close = df['Close_raw'].iloc[i + window_size + predict_days]
        current_day_close = df['Close_raw'].iloc[i + window_size - 1]
        
        threshold = 0.01  # 1%
        pct_change = (next_day_close - current_day_close) / current_day_close
        if pct_change > threshold:
            label = 1
        elif pct_change < -threshold:
            label = 0
        else:
            continue  # skip if change is too small

        X.append(window)
        Y.append(label)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, shuffle = False)
    
# Convert to tensors
X_train_tensor = torch.tensor(np.array(X_train), dtype = torch.float32)
Y_train_tensor = torch.tensor(np.array(Y_train), dtype = torch.float32)
X_test_tensor = torch.tensor(np.array(X_test), dtype = torch.float32)
Y_test_tensor = torch.tensor(np.array(Y_test), dtype = torch.float32)


# Create Dataset and DataLoader
train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)
train_dataloader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
test_dataloader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")

class StockPredicter(nn.Module):
    def __init__(self, input_size = num_features, hidden_size = 64, num_layers = 2):
        super().__init__()
        self.flatten = nn.Flatten()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.5)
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

pos_weight = torch.tensor([(len(Y_train) - sum(Y_train)) / sum(Y_train)])
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay = 1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

train_losses = []
test_losses = []

train_correct = train_total = test_correct = test_total = 0
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    train_correct = train_total = test_correct = test_total = 0
    for x, y in train_dataloader:
        x, y = x.to(device), y.to(device)
        y = y.view(-1, 1).float()
        optimizer.zero_grad()
        outputs = model(x)

        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).long().view(-1)
        train_correct += (preds == y.view(-1).long()).sum().item()
        train_total += y.view(-1).long().size(0)

        loss = loss_fn(outputs, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
    train_loss = running_loss / len(train_dataloader.dataset)
    train_losses.append(train_loss)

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
    print(f"Epoch {epoch+1}/{epochs} - Train loss: {train_loss}, Test loss: {test_loss}")
    print(f"Epoch {epoch+1}/{epochs} - Train accuracy: {100*train_correct/train_total}%, Test accuracy: {100*test_correct/test_total}%")
    print("Probs min/max:", probs.min().item(), probs.max().item())
    scheduler.step()
    torch.save(model.state_dict(), f"LSTM_Models/lstm_stock_predictor_{epoch}_{100*train_correct/train_total}%_{100*test_correct/test_total}%.pth")