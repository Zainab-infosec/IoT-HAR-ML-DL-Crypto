# Importing required libraries for reading ZIP archives and processing sensor data
import zipfile
import pandas as pd
import numpy as np

# Mapping our team's short activity codes to the official multi-label activity tags
LABEL_MAP = {
    'Class': ['SITTING', 'AT_SCHOOL', 'IN_CLASS', 'PHONE_ON_TABLE'],
    'Study_Home': ['SITTING', 'AT_HOME', 'STUDYING', 'COMPUTER_WORK', 'SURFING_THE_INTERNET', 'PHONE_ON_TABLE'],
    'Study_School': ['SITTING', 'AT_SCHOOL', 'STUDYING', 'COMPUTER_WORK', 'SURFING_THE_INTERNET', 'PHONE_ON_TABLE'],
    'Sleep': ['SLEEPING', 'AT_HOME', 'PHONE_AWAY_FROM_ME'],
    'Walk_Pocket': ['WALKING', 'PHONE_IN_POCKET'],
    'Walk_Hand': ['WALKING', 'PHONE_IN_HAND'],
    'Run': ['RUNNING', 'PHONE_IN_POCKET'],
    'Drive': ['SITTING', 'IN_A_CAR', 'PHONE_IN_BAG'],
    'Sitting': ['SITTING'],
    'Walking': ['WALKING'],
    'In Class': ['SITTING', 'AT_SCHOOL', 'IN_CLASS']
}

# Full list of activity labels used across our project dataset
ALL_LABELS = [
    'SITTING', 'WALKING', 'RUNNING', 'SLEEPING', 'AT_HOME', 'AT_SCHOOL',
    'IN_A_CAR', 'IN_CLASS', 'STUDYING', 'COMPUTER_WORK', 'SURFING_THE_INTERNET',
    'PHONE_IN_POCKET', 'PHONE_IN_HAND', 'PHONE_IN_BAG', 'PHONE_ON_TABLE', 'PHONE_AWAY_FROM_ME'
]

# Helper function to safely read a CSV from inside a Sensor Logger ZIP without crashing if it is missing or empty
def safe_read_csv_from_zip(z, csv_name):
    matches = [f for f in z.namelist() if f.endswith('/' + csv_name) or f == csv_name]
    if not matches:
        return pd.DataFrame()
    with z.open(matches[0]) as f:
        try:
            return pd.read_csv(f)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

# Calculates 3D magnitude and summarizes x, y, z axes into 20-second mean and standard deviation windows
def window_3d_sensor(z, csv_name, prefix):
    df = safe_read_csv_from_zip(z, csv_name)
    cols = [
        f'{prefix}:magnitude_stats:mean', f'{prefix}:magnitude_stats:std',
        f'{prefix}:3d:mean_x', f'{prefix}:3d:std_x',
        f'{prefix}:3d:mean_y', f'{prefix}:3d:std_y',
        f'{prefix}:3d:mean_z', f'{prefix}:3d:std_z'
    ]
    if df.empty or not {'time', 'x', 'y', 'z'}.issubset(df.columns):
        return pd.DataFrame(columns=cols)
        
    df['datetime'] = pd.to_datetime(df['time'], unit='ns')
    df = df.set_index('datetime')
    df['mag'] = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)
    
    res = df.resample('20s').agg({
        'mag': ['mean', 'std'],
        'x': ['mean', 'std'],
        'y': ['mean', 'std'],
        'z': ['mean', 'std']
    })
    res.columns = cols
    return res

# Aggregates specific numeric sensor columns (like GPS, battery, brightness, and audio) into 20-second windows
def window_specific_cols(z, csv_name, prefix, target_cols):
    df = safe_read_csv_from_zip(z, csv_name)
    expected_out_cols = [f'{prefix}:{col}_{stat}' for col in target_cols for stat in ['mean', 'std']]
    if df.empty or 'time' not in df.columns:
        return pd.DataFrame(columns=expected_out_cols)
        
    df['datetime'] = pd.to_datetime(df['time'], unit='ns')
    df = df.set_index('datetime')
    for col in target_cols:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    res = df[target_cols].resample('20s').agg(['mean', 'std'])
    res.columns = expected_out_cols
    return res.ffill().bfill()

# Converts network connection states (Wi-Fi, Cellular, Connected) into numeric flags over 20-second windows
def window_network(z):
    df = safe_read_csv_from_zip(z, 'Network.csv')
    expected_cols = ['network:is_wifi', 'network:is_cellular', 'network:is_connected']
    if df.empty or 'time' not in df.columns:
        return pd.DataFrame(columns=expected_cols)
        
    df['datetime'] = pd.to_datetime(df['time'], unit='ns')
    df = df.set_index('datetime')
    df['is_wifi'] = (df['type'].astype(str).str.lower() == 'wifi').astype(float)
    df['is_cellular'] = (df['type'].astype(str).str.lower() == 'cellular').astype(float)
    df['is_connected'] = df['isConnected'].fillna(False).astype(float)
    
    res = df[['is_wifi', 'is_cellular', 'is_connected']].resample('20s').mean()
    res.columns = expected_cols
    return res.ffill().bfill()

# Main function to extract, align, label, and export a single Sensor Logger ZIP recording into a clean CSV
def process_zip_to_csv(zip_path, output_csv, fallback_code=None):
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Process primary motion sensors
        acc = window_3d_sensor(z, 'Accelerometer.csv', 'raw_acc')
        gyro = window_3d_sensor(z, 'Gyroscope.csv', 'proc_gyro')
        mag = window_3d_sensor(z, 'Magnetometer.csv', 'raw_magnet')
        
        # Process environmental and device-state sensors
        loc = window_specific_cols(z, 'Location.csv', 'location', 
                                   ['latitude', 'longitude', 'altitude', 'speed', 'bearing', 'horizontalAccuracy', 'verticalAccuracy'])
        bat = window_specific_cols(z, 'Battery.csv', 'battery', ['batteryLevel'])
        bri = window_specific_cols(z, 'Brightness.csv', 'brightness', ['brightness'])
        mic = window_specific_cols(z, 'Microphone.csv', 'audio', ['dBFS'])
        net = window_network(z)
        
        # Align all sensor streams onto the Accelerometer timestamps
        base_idx = acc.index
        dfs = [acc]
        for other in [gyro, mag, loc, bat, bri, mic, net]:
            if other.empty:
                dfs.append(pd.DataFrame(np.nan, index=base_idx, columns=other.columns))
            else:
                dfs.append(other.reindex(base_idx).ffill().bfill())
                
        session_df = pd.concat(dfs, axis=1)
        
        # Read the session annotation (or use fallback_code) and apply binary activity labels
        ann = safe_read_csv_from_zip(z, 'Annotation.csv')
        active_code = fallback_code
        if not ann.empty and 'text' in ann.columns:
            active_code = str(ann['text'].iloc[0]).strip()
            print(f"Successfully detected annotation inside ZIP: '{active_code}'")
            
        for label in ALL_LABELS:
            session_df[f'label:{label}'] = 0
            
        if active_code in LABEL_MAP:
            for mapped_label in LABEL_MAP[active_code]:
                session_df[f'label:{mapped_label}'] = 1
        else:
            print(f"Warning: Short code '{active_code}' not found in LABEL_MAP!")
            
        # Drop any empty accelerometer rows and save the final cleaned session CSV
        session_df = session_df.dropna(how='all', subset=[c for c in session_df.columns if 'raw_acc' in c])
        session_df = session_df.reset_index()
        session_df.to_csv(output_csv, index=False)
        print(f"Success! Created clean file: '{output_csv}' with {len(session_df)} rows and {len(session_df.columns)} columns.")

# Run the processing pipeline on the selected recording ZIP
process_zip_to_csv('Zainab-Walk_Pocket_3.zip', 'Zainab-Walk_Pocket_3.csv', fallback_code='Walk_Pocket')