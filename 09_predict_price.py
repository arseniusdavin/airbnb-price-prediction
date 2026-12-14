# using the model to predict prices. 


import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import time

# Load dataset
file_path = 'AB_NYC_2019_Cleaned.csv'  # Replace with your file path
data = pd.read_csv(file_path)

# Step 1: Feature Engineering
data['log_price'] = np.log1p(data['price'])  # Apply log transformation to target

data['reviews_per_month'] = data['reviews_per_month'].fillna(0)  # Fill missing values in 'reviews_per_month'

data = data[data['price'] <= np.percentile(data['price'], 99)]  # Remove outliers in 'price'
data = data[data['minimum_nights'] <= np.percentile(data['minimum_nights'], 99)]  # Remove outliers in 'minimum_nights'

# Updated Features
features = data[
    ['latitude', 'longitude', 'minimum_nights', 'number_of_reviews',
     'reviews_per_month', 'calculated_host_listings_count', 'availability_365',
     'neighbourhood_group', 'room_type']
]
target = data['log_price']

# Separate categorical and numeric features
categorical_features = ['neighbourhood_group', 'room_type']
numeric_features = ['latitude', 'longitude', 'minimum_nights', 'number_of_reviews',
                    'reviews_per_month', 'calculated_host_listings_count', 'availability_365']

# Preprocessor pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ])

# Linear Regression Pipeline
pipeline_lr = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# Train the model with progress monitoring
start_time = time.time()
print("Training the Linear Regression model...")
pipeline_lr.fit(X_train, y_train)
end_time = time.time()
print(f"Training completed in {end_time - start_time:.2f} seconds.")

# Predictions
y_pred = pipeline_lr.predict(X_test)
y_pred_original_scale = np.expm1(y_pred)  # Convert predictions back to original scale

# Evaluate the model
mae = mean_absolute_error(np.expm1(y_test), y_pred_original_scale)
mse = mean_squared_error(np.expm1(y_test), y_pred_original_scale)

# Output results
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)

# Function for predictions
def predict_price(new_data):
    """
    Predict the price of Airbnb listings using the trained model.

    Args:
        new_data (pd.DataFrame): A DataFrame containing the following columns:
            - latitude
            - longitude
            - minimum_nights
            - number_of_reviews
            - reviews_per_month
            - calculated_host_listings_count
            - availability_365
            - neighbourhood_group
            - room_type

    Returns:
        np.ndarray: Predicted prices in the original scale.
    """
    # Predict log-transformed price
    log_price_pred = pipeline_lr.predict(new_data)
    # Convert to original scale
    price_pred = np.expm1(log_price_pred)
    return price_pred

# Example: New data for prediction
new_data = pd.DataFrame({
    'latitude': [40.7128],
    'longitude': [-74.0060],
    'minimum_nights': [3],
    'number_of_reviews': [5],
    'reviews_per_month': [0.5],
    'calculated_host_listings_count': [2],
    'availability_365': [200],
    'neighbourhood_group': ['Manhattan'],
    'room_type': ['Entire home/apt']
})

# Make a prediction
predicted_price = predict_price(new_data)
print("Predicted Price:", predicted_price[0])
