import pandas as pd

# Load the dataset
file_path = 'AB_NYC_2019.csv'
airbnb_data = pd.read_csv(file_path)

# Initial exploration
print(airbnb_data.head())       # Displays the first few rows
print(airbnb_data.columns)      # Displays the column names
print(airbnb_data.info())       # Displays data types and non-null counts
print(airbnb_data.describe())   # Displays summary statistics for numerical columns
print(airbnb_data.shape)        # Displays the shape of the DataFrame

# Identify missing values
print("\nMissing Values Summary:\n", airbnb_data.isnull().sum())

# Handle missing values
missing_reviews = airbnb_data['reviews_per_month'].isnull()
airbnb_data['name'] = airbnb_data['name'].fillna('Unknown')
airbnb_data['host_name'] = airbnb_data['host_name'].fillna('Unknown')
airbnb_data['last_review'] = airbnb_data['last_review'].fillna('Unknown')
airbnb_data['reviews_per_month'] = airbnb_data['reviews_per_month'].fillna(0)

# Verify that missing values are handled
print("\nRemaining Missing Values After Cleaning:\n", airbnb_data.isnull().sum())

# Save the cleaned data to a new file
cleaned_file_path = 'AB_NYC_2019_Cleaned.csv'
airbnb_data.to_csv(cleaned_file_path, index=False)
print(f"\nCleaned data saved to {cleaned_file_path}")

# Find one row where 'reviews_per_month' was initially missing
missing_review_row = missing_reviews.idxmax()
print("\nRow number where 'reviews_per_month' was missing:", missing_review_row)
