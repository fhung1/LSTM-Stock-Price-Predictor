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
tickers = ['ORCL']
start_date = "2015-01-01"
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

entry_prices = []
exit_prices = []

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

        if next_day_close > current_day_close:
            label = 1
        elif next_day_close < current_day_close:
            label = 0
        X.append(window)
        Y.append(label)

        entry_prices.append(current_day_close)
        exit_prices.append(next_day_close)
    
# Convert to tensors
X_test_tensor = torch.tensor(np.array(X), dtype = torch.float32)
Y_test_tensor = torch.tensor(np.array(Y), dtype = torch.float32)


# Create Dataset and DataLoader
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)
test_dataloader = DataLoader(test_dataset, batch_size = batch_size, shuffle = False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")

class StockPredicter(nn.Module):
    def __init__(self, input_size = num_features, hidden_size = 64, num_layers = 2):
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

model.eval()
threshold = 0.525
predict_days = 7
initial_cash = 10000
cash = initial_cash
position = 0
returns = []
fee_rate = 0.001

strategies = pd.DataFrame(columns=['model_returns', 'sp500_returns', 'stockTracker_returns'])

with torch.no_grad():
    for i in range(0, len(X) - predict_days, predict_days):
        X_input = torch.tensor(X[i], dtype=torch.float32).unsqueeze(0).to(device)  # shape: [1, window_size, num_features]
        output = model(X_input)
        prob = torch.sigmoid(output).item()  # probability of class 1 (price increase)

        entry_price = entry_prices[i]
        exit_price = exit_prices[i]

        # Simulate trade if confident enough
        if prob > threshold:
            pct_return = (exit_price - entry_price) / entry_price
            fee = cash * fee_rate
            cash -= fee
            cash *= (1 + pct_return)
            returns.append(pct_return)
        else:
            returns.append(0.0)

total_return = (cash - initial_cash) / initial_cash
print(f"Final value: ${cash}")
print(f"Total return: {total_return * 100}%")
print(f"Average weekly return: {np.mean(returns) * 100}%")
print(f"Number of trades: {sum([r != 0 for r in returns])}/{len(returns)}")

sp500 = yf.download('^GSPC', start = start_date, end = end_date, interval='1wk')
sp500['Weekly Return'] = sp500['Close'].pct_change().fillna(0)
sp500_returns = sp500['Weekly Return'].values

stockTracker = yf.download(ticker, start = start_date, end = end_date, interval='1wk')
stockTracker['Weekly Return'] = stockTracker['Close'].pct_change().fillna(0)
stockTracker_returns = stockTracker['Weekly Return'].values

min_len = min(len(returns), len(sp500), len(stockTracker))
model_returns = np.array(returns[:min_len])
sp500_returns = sp500['Weekly Return'].values[:min_len]
stockTracker_returns = stockTracker['Weekly Return'].values[:min_len]

# Convert returns list to numpy array for convenience
returns_array = np.array(returns)

# Calculate cumulative returns: (1 + r1) * (1 + r2) * ... - 1
strategies["model_returns"] = np.cumprod(1 + returns_array) - 1
strategies["sp500_returns"] = np.cumprod(1 + sp500_returns) - 1
strategies["stockTracker_returns"] = np.cumprod(1 + stockTracker_returns) - 1

strategies['Date'] = sp500.index[:len(strategies)]
print(strategies["Date"])

# Plot cumulative returns
plt.figure(figsize=(12, 6))
plt.plot(strategies["Date"], strategies["model_returns"] * 100, label='Model Cumulative Return')
plt.plot(strategies["Date"], strategies["sp500_returns"] * 100, label='S&P 500 Cumulative Return', alpha=0.7)
plt.plot(strategies["Date"], strategies["stockTracker_returns"] * 100, label=f'{tickers[0]} Cumulative Return', alpha=0.5)
plt.title('Cumulative Returns: Model vs selected Stock vs S&P 500')
plt.xlabel('Date')
plt.ylabel('Cumulative Return (%)')
plt.legend()
plt.grid(True)
plt.show()