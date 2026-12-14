import pandas as pd

file_path = 'AB_NYC_2019.csv'
airbnb_data = pd.read_csv(file_path)

print(airbnb_data.head())       # Displays the first few rows
print(airbnb_data.columns)      # Displays the column names
print(airbnb_data.info())       # Displays data types and non-null counts
print(airbnb_data.describe())   # Displays summary statistics for numerical columns
print(airbnb_data.shape)        # Displays the shape of the DataFrame
