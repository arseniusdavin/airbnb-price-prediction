# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load the dataset
df = pd.read_csv('AB_NYC_2019_Cleaned.csv')

# Select relevant features and target
features = ['latitude', 'longitude', 'availability_365', 'reviews_per_month', 'number_of_reviews']
target = 'price'

# Drop rows with missing values in selected features and target
data = df[features + [target]].dropna()

# Split the data into training and testing sets
X = data[features]
y = data[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a simple linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions and evaluate model performance
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error: {mae}")

# Analyze model predictions
results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
results['Error'] = results['Actual'] - results['Predicted']

# Identify areas where the model performs poorly
results['Absolute Error'] = results['Error'].abs()
poor_performance = results.sort_values(by='Absolute Error', ascending=False).head(10)

# Display insights
print("\nTop 10 Poorly Predicted Listings:")
print(poor_performance)

# Suggestions for improvement can include feature engineering, removing outliers, or using advanced models like Random Forest or Gradient Boosting.
