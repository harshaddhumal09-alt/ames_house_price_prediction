# Ames House Price Prediction

End-to-end regression pipeline to predict house sale prices
(1,460 records, 79 features).

## Tools
Python, Pandas, Scikit-learn, XGBoost, LightGBM

## Approach
- Handled missing values in 19 columns
- Removed 2 high-leverage outliers
- Engineered 11 new features (TotalSF, TotalBath, HouseAge, etc.)
- Log-transformed SalePrice
- Compared Linear, Ridge, Lasso, Random Forest, XGBoost, LightGBM
- Tuned XGBoost with 5-fold RandomizedSearchCV

## Results (Tuned XGBoost, test set)
| R² | RMSE | MAE |
|----|------|-----|
| 0.91 | ~$19.1K | ~$13.9K |

## Visualizations
![Actual vs Predicted](Visualization/actual_vs_predicted.png)
![Feature Importance](Visualization/feature_importance.png)

