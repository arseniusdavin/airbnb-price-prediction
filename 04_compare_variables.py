import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
file_path = 'AB_NYC_2019_Cleaned.csv'
data = pd.read_csv(file_path)

# Summary statistics for numerical variables
print(data.describe())

# Frequency counts for categorical variables (e.g., room type)
print(data['room_type'].value_counts())


# 1. Neighbourhood Group vs. Price (Bar Plot)
data.groupby('neighbourhood_group')['price'].mean().plot(kind='bar', title='Average Price by Neighbourhood Group')
plt.xlabel('Neighbourhood Group')
plt.ylabel('Average Price')
plt.xticks(rotation=45)
plt.show()

# 2. Room Type vs. Price (Bar Plot)
data.groupby('room_type')['price'].mean().plot(kind='bar', title='Average Price by Room Type')
plt.xlabel('Room Type')
plt.ylabel('Average Price')
plt.xticks(rotation=45)
plt.show()

# 3. Neighbourhood Group vs. Availability (Bar Plot)
data.groupby('neighbourhood_group')['availability_365'].mean().plot(kind='bar', title='Average Availability by Neighbourhood Group')
plt.xlabel('Neighbourhood Group')
plt.ylabel('Average Days Available')
plt.xticks(rotation=45)
plt.show()

# 4. Price vs. Number of Reviews (Scatter Plot)
plt.scatter(data['price'], data['number_of_reviews'], alpha=0.5)
plt.title('Price vs. Number of Reviews')
plt.xlabel('Price')
plt.ylabel('Number of Reviews')
plt.ylim(0, 200)  # Limit for better visualization
plt.show()

# 5. Room Type vs. Reviews per Month (Bar Plot)
data.groupby('room_type')['reviews_per_month'].mean().plot(kind='bar', title='Average Reviews per Month by Room Type')
plt.xlabel('Room Type')
plt.ylabel('Average Reviews per Month')
plt.xticks(rotation=45)
plt.show()

# Group by 'neighbourhood_group' and 'room_type', then calculate the mean availability
avg_availability = data.groupby(['neighbourhood_group', 'room_type'])['availability_365'].mean().unstack()

# Plot the results
avg_availability.plot(kind='bar', figsize=(10, 6), title='Average Availability by Neighbourhood Group and Room Type')
plt.xlabel('Neighbourhood Group')
plt.ylabel('Average Availability (Days)')
plt.xticks(rotation=45)
plt.legend(title='Room Type')
plt.show()
