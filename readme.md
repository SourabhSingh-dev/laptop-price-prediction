# Laptop Price Prediction – Regression with Regularization

A structured machine learning project predicting laptop prices using regression techniques, focusing on multicollinearity handling and coefficient regularization (OLS, Ridge, Lasso, ElasticNet).

## Objective

Build a regression model to estimate laptop prices using hardware specifications and compare:

Linear Regression (OLS)
Ridge Regression
Lasso Regression
ElasticNet

with emphasis on:
Impact of multicollinearity (VIF analysis)
Effect of L1/L2 regularization on coefficients
Performance comparison (MAE, RMSE, R²)
Residual behavior

## Dataset

Dataset sourced from a Spanish e-commerce website (2160 laptops, 12 raw features).

Raw features
Column	Description
Laptop	Model name (identifier)
Status	New / Refurbished
Brand	Laptop brand
Model	Variant name
CPU	Processor text description
GPU	Graphics card description
RAM	Memory (GB)
Storage	Disk capacity (GB)
Storage type	SSD / eMMC
Screen	Screen size (inches)
Touch	Touchscreen support
Final Price	Target variable
🛠 Data Cleaning & Feature Engineering
Key steps

Removed identifier & high-cardinality/text columns (Laptop, Model, GPU, raw CPU, raw Brand)
Fixed 1 invalid row (Storage = 0)
Imputed missing screen & storage type
Collapsed brands into 10 groups to reduce sparsity
Engineered CPU tiers (i3, i5, i7, i9, Ryzen5, M1, etc.)
Binary encoding for: Status, Touch, Storage type
One-hot encoded CPU tiers & Brand (with drop_first=True)
Removed high-VIF columns (Storage type, Screen)
Scaled numeric features (RAM, Storage) after train-test split

## Modeling

Train / Test Split
80% training / 20% testing
MinMax scaling applied on training only
Models Evaluated
Linear Regression (OLS)
Ridge Regression
Lasso Regression
Elastic Net
Evaluation Metrics
MAE
RMSE
R² Score
Residual Analysis

## Results
Model	MAE	    RMSE 	R²
OLS	    350.83	281,057	0.6952
Ridge	350.83	281,059	0.6952
Lasso	350.83	281,059	0.6952
ElasticNet	350.96	281,299	0.6949

## Observations

Regularization produced no performance improvement
Coefficients nearly identical across models
Multicollinearity already addressed through VIF reduction
Residuals normally centered with fan-out shape (heteroscedasticity)

## Key Feature Insights

Top positive drivers of price:
Storage capacity
RAM
Premium CPUs (i7 / i9 / Ryzen7 / Ryzen9 / M1 / M2)
Touchscreen
Brand prestige (Microsoft, Apple, Dell)
Lower/negative drivers:
Pentium, Celeron, Ryzen3 tier processors
Some budget brands

## Limitations

Model accuracy limited by missing important predictors:
GPU performance tier
Display resolution / refresh rate
Build quality
Year / generation
Battery & cooling specs
Non-linear methods (Tree/GBM/NN) could improve performance.

## Conclusion

Baseline OLS regression achieved R² = 0.695 and outperformed Ridge, Lasso, 
and ElasticNet. Proper multicollinearity handling through VIF and feature 
selection resulted in stable coefficients and no benefit from regularization. 
Price is primarily driven by storage, RAM, CPU tier, touchscreen capability, 
and premium brand effects.

## Project Structure

Laptop-Price-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   └── 02_modeling.ipynb
│
├── results/
│   ├── metrics.csv
│   └── residual_plots/
│
└── README.md

## If you like this project, give it a star on GitHub.