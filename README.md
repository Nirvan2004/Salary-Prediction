# Salary Prediction using Polynomial Regression

## Objective
This mini-project demonstrates the application of Polynomial Regression to predict employee salaries based on job position levels. Since corporate compensation often grows non-linearly at higher executive levels, linear models underfit the data. This project models the exponential trajectory of position-salary data to enable accurate predictions.

## Dataset Link
- **Kaggle Dataset**: [Position Salaries Dataset](https://www.kaggle.com/datasets/akram24/position-salaries)
- **Features**: `Position` (job title), `Level` (numerical level 1–10; input feature $X$), `Salary` (annual salary in USD; target variable $y$).
- *Note: `Position_Salaries.csv` is excluded from git tracking per dataset redistribution terms. You can download it directly from Kaggle and place it in the project root directory.*

## Libraries Used
- `pandas` — Data loading, inspection, and manipulation
- `numpy` — Fine-grained array generation for smooth curve plotting
- `scikit-learn` — Data splitting (`train_test_split`), polynomial feature creation (`PolynomialFeatures`), linear regression modeling (`LinearRegression`), and evaluation metrics (`MAE`, `MSE`, `R²`)
- `matplotlib` — Data visualization and polynomial curve plotting

## Methodology
1. **Data Understanding**: Loaded the 10-row dataset, analyzed structural metadata using `info()` and `describe()`, and designated `Level` as the input feature ($X$) and `Salary` as the target ($y$).
2. **Data Preprocessing**: Verified missing values (`isnull().sum()`) and split the data into training (80%) and testing (20%) subsets with `random_state=42`.
3. **Model Development**: Applied `PolynomialFeatures(degree=3)` transformation to capture non-linear feature curves, and fitted a `LinearRegression` estimator on the transformed polynomial features.
4. **Model Evaluation**: Evaluated model performance on the test set using standard metrics (MAE, MSE, $R^2$) and visualized original data points alongside a fine-grained, smooth polynomial regression curve.

## Results
- **Mean Absolute Error (MAE)**: `$70,635.25`
- **Mean Squared Error (MSE)**: `6,263,853,282.86`
- **$R^2$ Score**: `0.8763` (87.63% of test variance explained)

**Key Takeaway**: Polynomial Regression of degree 3 successfully captures the accelerating salary growth curve across position levels with high predictive accuracy ($R^2 \approx 0.876$).

## Conclusion
In this project, we built a Polynomial Regression model (degree 3) to predict employee salaries based on their position levels. The dataset exhibits a non-linear, exponentially increasing relationship between job position level and salary, particularly at executive levels (Level 8–10). While standard Linear Regression assumes a constant rate of change along a straight line ($y = \beta_0 + \beta_1 x$), Polynomial Regression models non-linear behavior by introducing higher-order polynomial feature terms ($y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3$).

A concrete advantage of Polynomial Regression for this dataset is its ability to accurately capture the steep curve in executive compensation without underfitting lower-level positions or dramatically underestimating high-level salaries. Despite the small dataset size (~10 rows), the degree-3 polynomial curve achieves a strong test set R² score of ~0.876, capturing the overall curvature effectively.
