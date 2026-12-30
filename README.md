# House Price Prediction using Voting Regression

An end-to-end **supervised machine learning regression project** that predicts house selling prices using an ensemble of three independent regressors. It implements Scikit-learn's `VotingRegressor` and compares the ensemble against its component models and a median-price baseline.

## Problem Statement

House selling prices depend on several factors, such as location, living area, construction quality, property age, condition and number of rooms. The objective is to combine multiple regression models to learn these relationships and predict the selling prices of unseen properties.

## Project Overview

| Item | Description |
|---|---|
| Machine learning type | Supervised learning |
| Problem type | Regression |
| Ensemble algorithm | Voting Regressor |
| Component regressors | Random Forest, Extra Trees, Histogram Gradient Boosting |
| Target | `price` (USD) |
| Evaluation metrics | MAE, RMSE and R² |

## Dataset

The project uses the supplied King County house sales dataset, `kc_house_data(1).csv`.

| Dataset detail | Value |
|---|---:|
| Records | 21,613 |
| Original columns | 21 |
| Unique property IDs | 21,436 |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Repeated IDs beyond first occurrence | 177 |
| Sale period | May 2014 – May 2015 |
| Final model input features | 21 |
| Training rows | 17,289 |
| Testing rows | 4,324 |

### Important dataset features

| Feature | Description |
|---|---|
| `price` | Actual selling price in dollars (target) |
| `bedrooms`, `bathrooms`, `floors` | House configuration |
| `sqft_living`, `sqft_lot` | Living space and land area |
| `waterfront`, `view` | Waterfront and view characteristics |
| `condition`, `grade` | Property condition and construction/design quality |
| `sqft_above`, `sqft_basement` | Above-ground and basement areas |
| `yr_built`, `yr_renovated` | Construction and renovation years |
| `zipcode`, `lat`, `long` | Location |
| `sqft_living15`, `sqft_lot15` | Area measurements for nearby homes |
| `id`, `date` | Property identifier and sale date |

## Technologies Used

- Python and Jupyter Notebook
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Joblib and Threadpoolctl

## Project Workflow

1. **Load and inspect the dataset:** Check dimensions, data types, summary statistics, duplicates and missing values.
2. **Exploratory data analysis:** Explore price distribution, living area, construction quality, geographic patterns and correlations.
3. **Feature engineering:** Derive sale year, sale month, house age, renovation indicator and years since renovation. Clip negative house ages to zero for new-construction records. Drop the raw ID, raw sale date and original construction/renovation years from the inputs.
4. **Group-based data splitting:** Use property IDs to prevent repeated sales of the same house from crossing the training and test partitions. Hold out approximately 20% of property groups for testing; split the rest into 13,838 fitting rows and 3,451 validation rows.
5. **Train component regressors:** Fit Random Forest, Extra Trees and Histogram Gradient Boosting on the fitting subset.
6. **Select voting weights:** Compare equal-weight voting and a positive weight grid using validation RMSE only.
7. **Refit:** Train the final weighted Voting Regressor on all 17,289 training records.
8. **Evaluate:** Compare individual regressors, equal-weight voting, weighted voting and a median baseline on the independent test partition.
9. **Predict and export:** Predict the price of an unseen property and export a reusable fitted model.

## Voting Regression

Voting Regression is an ensemble method that combines predictions from independently fitted regression models.

Equal voting calculates the arithmetic average:

```text
Final prediction = (Prediction 1 + Prediction 2 + Prediction 3) / 3
```

Weighted voting assigns different importance to each model:

```text
Final prediction = (w1 × P1 + w2 × P2 + w3 × P3) / (w1 + w2 + w3)
```

The idea is that models with different learning mechanisms may make different errors, and combining the predictions can improve generalization. This is not guaranteed to outperform the strongest individual model.

### Component models

| Algorithm | Concept | Important settings |
|---|---|---|
| Random Forest Regressor | Averages bootstrap-trained decision trees | 120 estimators, depth 18, min_samples_leaf 2, max_features 0.85 |
| Extra Trees Regressor | Averages randomized decision trees | 160 estimators, depth 18, min_samples_leaf 2, max_features 0.90 |
| Histogram Gradient Boosting Regressor | Fits trees sequentially to reduce prediction loss using feature bins | 400 iterations, learning rate 0.06, max_leaf_nodes 42, min_samples_leaf 15, L2 regularization 2 |

The model hyperparameters are fixed reasonable defaults for this project, not exhaustively tuned. The validation search considers 37 weight configurations, including equal voting. All grid weights are positive with at least 10% assigned to each component.

### Validation performance and selected weights

| Candidate | Validation RMSE |
|---|---:|
| Random Forest | $120,843.54 |
| Extra Trees | $120,976.58 |
| Histogram Gradient Boosting | $113,562.22 |
| Equal voting | $112,556.54 |
| Selected weighted voting | $110,855.73 |

| Component model | Voting weight |
|---|---:|
| Random Forest | 20.00% |
| Extra Trees | 20.00% |
| Histogram Gradient Boosting | 60.00% |

The weighted configuration is selected by minimum validation RMSE, before inspecting the final test results.

## Model Performance

The following metrics were obtained by executing the notebook on the provided dataset.

| Model / evaluation split | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Median baseline (test) | $225,269.18 | $385,664.53 | -0.0649 |
| Random Forest (test) | $68,017.32 | $121,682.18 | 0.8940 |
| Extra Trees (test) | $69,518.19 | $126,253.85 | 0.8859 |
| Histogram Gradient Boosting (test) | $63,356.92 | $116,620.11 | 0.9026 |
| Equal voting (test) | $64,392.85 | $116,106.41 | 0.9035 |
| Weighted voting (test) | $62,982.14 | $114,572.10 | 0.9060 |
| Weighted voting (train) | $35,073.22 | $52,717.97 | 0.9792 |

- **MAE:** Average absolute prediction error in dollars.
- **RMSE:** Square root of the average squared prediction error, giving larger mistakes more weight.
- **R²:** Coefficient of determination, which measures the proportion of price variation explained relative to the mean-price predictor. It is not a classification accuracy percentage.

The weighted voting model achieved a test R² of **0.9060** and reduced test RMSE by **70.29%** compared with the median baseline.

The lowest observed test RMSE belongs to **Weighted voting (test)**. This comparison is reported after fitting; the test set is not used to reselect the voting weights. Review the table to compare voting with the strongest individual model.

### Feature Importance

Ensemble feature importance is estimated through permutation importance on a reproducible subset of up to 800 test rows, with two repetitions per feature. The most influential features under this diagnostic include **lat, sqft_living, grade, long**.

Permutation importance measures how much prediction error worsens after shuffling a feature. Correlated features and small diagnostic samples can influence importance, and it does not establish causation.

## Notebook Visualizations

- Price and log-price distributions
- Living area versus selling price
- Price by construction grade
- Geographic distribution of house prices
- Pearson correlation heatmap
- Validation RMSE and selected voting weights
- Test MAE and RMSE comparison of all models
- Actual versus predicted prices
- Residual analysis
- Voting ensemble permutation importance

## Sample House Price Prediction

A held-out property demonstrates how the component predictions combine:

| Component | Predicted price | Weight |
|---|---:|---:|
| Random Forest | $511,670.59 | 20.00% |
| Extra Trees | $514,101.53 | 20.00% |
| Histogram Gradient Boosting | $487,938.62 | 60.00% |

| Final result | Price |
|---|---:|
| Actual selling price | $510,000.00 |
| Weighted voting prediction | $497,917.60 |
| Absolute error | $12,082.40 |

The example is a single prediction rather than an estimate of overall test performance.

## Repository Structure

```text
House-Price-Prediction-Voting-Regression/
├── House_Price_Prediction_Voting_Regressor.ipynb
├── kc_house_data.csv
└── README.md
```

The notebook also supports the simplified dataset filename `kc_house_data.csv`. Place the original dataset beside the notebook.

## Installation and Usage

### 1. Install dependencies

```bash
python -m pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2,<2" joblib threadpoolctl jupyter
```

The notebook was tested using Python 3.12.16 and Scikit-learn 1.8.0. Minor metric differences may occur with other library versions.

### 2. Launch the notebook

```bash
jupyter notebook
```

Open `House_Price_Prediction_Voting_Regressor.ipynb` and select **Run All** to reproduce the workflow.

### 3. Optional model export

The final export cell generates:

- `house_price_voting_regressor.joblib` — trained VotingRegressor, including all component estimators and weights.
- `house_price_voting_features.json` — expected raw and processed feature names and weights.

The exported model accepts engineered input features. Retain the notebook's `make_features()` function for consistent date and age transformations. These model files are generated by running the notebook, not required inputs. Only load trusted Joblib files.

## Limitations and Future Scope

- The training and test records represent historical King County sales from 2014–2015, not current market prices.
- The test partition is grouped by property ID rather than separated chronologically.
- Luxury and unusual homes may be harder to predict.
- Numeric ZIP-code splits only approximate the categorical geography of postal codes.
- The fixed component settings and coarse weight search do not represent exhaustive tuning.
- The weighted ensemble is not guaranteed to beat the strongest individual model.

Future work could include newer market data, group-aware cross-validation, chronological testing, optimized hyperparameters, more component models, categorical location encoding and prediction intervals.

## Conclusion

Voting Regression effectively combines multiple tree-based regressors to predict house selling prices. The weighted ensemble achieves a test R² of **0.9060** and RMSE of **$114,572.10**, demonstrating substantial improvement over a median baseline. Independent model comparisons and validation-based weighting make the ensemble's behavior and limitations transparent.