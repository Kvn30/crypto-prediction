# import pandas as pd
# import numpy as np
# import os
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_squared_error
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt

# # Fix path and install scikit-learn
# data_path = r"C:\Users\vinee\Downloads\archive\coin_Stellar.csv"

# df = pd.read_csv(data_path)

# # Check data structure
# print(df.head())

# # Convert 'Date' to datetime and sort
# df['Date'] = pd.to_datetime(df['Date'])
# df.sort_values('Date', inplace=True)

# # Create lag features (previous days' close prices)
# def create_features(data, lags=5):
#     for i in range(1, lags + 1):
#         data[f'Close_lag_{i}'] = data['Close'].shift(i)
#     return data

# df = create_features(df)

# # Drop rows with NaN values (from shifting)
# df.dropna(inplace=True)

# # Define features and target
# features = [col for col in df.columns if 'lag' in col]
# target = 'Close'

# X = df[features]
# y = df[target]

# # Split into train and test
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# # Train Random Forest
# model = RandomForestRegressor(n_estimators=100, random_state=42)
# model.fit(X_train, y_train)

# # Predict and evaluate
# y_pred = model.predict(X_test)
# rmse = np.sqrt(mean_squared_error(y_test, y_pred))
# print(f'Root Mean Squared Error: {rmse:.2f}')

# # Plot actual vs predicted
# plt.figure(figsize=(12, 6))
# plt.plot(df['Date'].iloc[-len(y_test):], y_test, label='Actual', marker='o')
# plt.plot(df['Date'].iloc[-len(y_test):], y_pred, label='Predicted', marker='x')
# plt.legend()
# plt.title('Random Forest Prediction of BTC Closing Price')
# plt.xlabel('Date')
# plt.ylabel('Price')
# plt.grid(True)
# plt.show()

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# Folder containing all CSVs
data_folder = r"C:\Users\vinee\Downloads\archive"

# Get all CSV filenames
csv_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]

# Set up the plot
plt.figure(figsize=(14, 7))
colors = plt.cm.get_cmap('tab10', len(csv_files))  # Distinct colors

for idx, filename in enumerate(csv_files):
    file_path = os.path.join(data_folder, filename)
    try:
        df = pd.read_csv(file_path)
        
        if 'Date' not in df.columns or 'Close' not in df.columns:
            print(f"Skipping {filename} due to missing 'Date' or 'Close' column.")
            continue
        
        df['Date'] = pd.to_datetime(df['Date'])
        df.sort_values('Date', inplace=True)

        # Create lag features
        def create_features(data, lags=5):
            for i in range(1, lags + 1):
                data[f'Close_lag_{i}'] = data['Close'].shift(i)
            return data

        df = create_features(df)
        df.dropna(inplace=True)

        features = [col for col in df.columns if 'lag' in col]
        target = 'Close'

        X = df[features]
        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Plot actual vs predicted
        dates = df['Date'].iloc[-len(y_test):]
        plt.plot(dates, y_pred, label=filename.replace('.csv', ''), color=colors(idx))

    except Exception as e:
        print(f"Error processing {filename}: {e}")

# Final plot settings
plt.title("Random Forest Predicted Closing Prices (Multiple Coins)")
plt.xlabel("Date")
plt.ylabel("Predicted Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
