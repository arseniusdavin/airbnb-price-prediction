import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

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

# Advanced Model Pipeline (Random Forest)
pipeline_rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(random_state=42))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# Hyperparameter Tuning
param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth': [10, 20, None],
    'model__min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(pipeline_rf, param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
grid_search.fit(X_train, y_train)

# Best model from GridSearch
best_model = grid_search.best_estimator_

# Predictions
y_pred = best_model.predict(X_test)
y_pred_original_scale = np.expm1(y_pred)  # Convert predictions back to original scale

# Evaluate the model
mae = mean_absolute_error(np.expm1(y_test), y_pred_original_scale)
mse = mean_squared_error(np.expm1(y_test), y_pred_original_scale)

# Output results
print("Best Parameters:", grid_search.best_params_)
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
