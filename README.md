# Airbnb Price Prediction

A step-by-step data science project in Python, using New York City Airbnb listings. It goes from opening a dataset to predicting the price of a new listing.

I use this project to teach data science.

| Step | Script |
|---|---|
| Explore the data | `01_explore_data.py` |
| Fill in missing values | `02_clean_data.py` |
| Draw charts | `03_charts.py` |
| Compare areas and room types | `04_compare_variables.py` |
| First model, using location and room type | `05_location_model.py` |
| Find where a model is most wrong | `06_find_big_errors.py` |
| Better linear regression, without extreme values | `07_linear_regression.py` |
| Random forest with a settings search | `08_random_forest.py` |
| Predict the price of a new listing | `09_predict_price.py` |

## Run it

1. Download the **New York City Airbnb Open Data** dataset from Kaggle and put `AB_NYC_2019.csv` in this folder. The data is not included here.
2. `pip install -r requirements.txt`
3. Run the scripts in order. Step 2 creates the cleaned file that the later steps use.

Step 8 trains 81 models to find the best settings, so it can take a long time.

## AI help

I wrote this project with help from AI.

## License

MIT. See [LICENSE](LICENSE).
