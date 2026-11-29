# Importing pandas for data merging and glob to automatically locate all individual activity CSVs
import pandas as pd
import glob

# Locate every cleaned activity CSV file belonging to Zainab in the current folder
csv_files = glob.glob("Zainab-*.csv")
print(f"Total CSV files found: {len(csv_files)}")

# Read each activity CSV and store it in a list before combining
df_list = []
for file in csv_files:
    df = pd.read_csv(file)
    df_list.append(df)

# Stack all individual activity sessions into one unified dataset
final_df = pd.concat(df_list, ignore_index=True)

# Export the combined personal dataset to CSV
final_df.to_csv("Zainab_Private_Dataset.csv", index=False)
print(f"Master dataset created successfully. Total Rows: {len(final_df)}, Total Columns: {len(final_df.columns)}")