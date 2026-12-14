import pandas as pd

# Load the dataset
file_path = 'AB_NYC_2019_Cleaned.csv'
data = pd.read_csv(file_path)

# Summary statistics for numerical variables
print(data.describe())

# Frequency counts for categorical variables (e.g., room type)
print(data['room_type'].value_counts())

import matplotlib.pyplot as plt

# Histogram for price
data['price'].plot(kind='hist', bins=50, edgecolor='black', title='Price Distribution')
plt.xlabel('Price')
plt.show()

# Bar plot for room type
data['room_type'].value_counts().plot(kind='bar', title='Room Type Counts')
plt.xlabel('Room Type')
plt.ylabel('Count')
plt.show()

# Boxplot for price to identify outliers
data['price'].plot(kind='box', title='Boxplot of Price')
plt.show()
