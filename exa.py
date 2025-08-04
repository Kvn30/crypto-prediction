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

# Store processed DataFrames
processed_data = {}
common_start_date = None
common_end_date = None

# First pass: process and align data, collect common date range
for filename in csv_files:
    file_path = os.path.join(data_folder, filename)
    try:
        df = pd.read_csv(file_path)
        
        if 'Date' not in df.columns or 'Close' not in df.columns:
            print(f"Skipping {filename} due to missing 'Date' or 'Close' column.")
            continue
        
        df['Date'] = pd.to_datetime(df['Date'])
        df.sort_values('Date', inplace=True)

        # Create lag features
        for i in range(1, 6):
            df[f'Close_lag_{i}'] = df['Close'].shift(i)

        df.dropna(inplace=True)

        # Update common date range
        start_date = df['Date'].min()
        end_date = df['Date'].max()

        if common_start_date is None or start_date > common_start_date:
            common_start_date = start_date
        if common_end_date is None or end_date < common_end_date:
            common_end_date = end_date

        processed_data[filename] = df

    except Exception as e:
        print(f"Error processing {filename}: {e}")

# Set up the plot
plt.figure(figsize=(14, 7))
colors = plt.cm.get_cmap('tab10', len(processed_data))

# Second pass: model and plot within common date range
for idx, (filename, df) in enumerate(processed_data.items()):
    try:
        # Trim to common date range
        df = df[(df['Date'] >= common_start_date) & (df['Date'] <= common_end_date)].copy()

        features = [col for col in df.columns if 'lag' in col]
        target = 'Close'

        X = df[features]
        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        dates = df['Date'].iloc[-len(y_test):]
        plt.plot(dates, y_pred, label=filename.replace('.csv', ''), color=colors(idx))

    except Exception as e:
        print(f"Error modeling {filename}: {e}")

# Final plot settings
plt.title("Random Forest Predicted Closing Prices (Aligned Dates)")
plt.xlabel("Date")
plt.ylabel("Predicted Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
