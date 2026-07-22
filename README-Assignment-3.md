# Salary Prediction using Polynomial Regression

## Objective
To estimate an employee's salary based on their position level, using
Polynomial Regression to capture the non-linear relationship between
level and salary.

## Dataset
Position Salaries Dataset (Kaggle):
https://www.kaggle.com/datasets/akram24/position-salaries

>

## Libraries Used
- pandas
- numpy
- matplotlib
- scikit-learn (`train_test_split`, `PolynomialFeatures`,
  `LinearRegression`, evaluation metrics)

## Methodology
1. **Data Understanding** — Loaded the dataset with Pandas, inspected the
   first five records, identified `Level` as the input feature and
   `Salary` as the target variable, and reviewed dataset info and summary
   statistics.
2. **Data Preprocessing** — Checked for missing values, selected `Level`
   as the feature (dropping the text-only `Position` column, which just
   labels the same information), and split the data into 80% training and
   20% testing sets.
3. **Model Development** — Transformed `Level` into polynomial features of
   degree 3, then trained a Linear Regression model on the transformed
   features to predict `Salary`.
4. **Model Evaluation** — Evaluated the model using MAE, MSE, and R²
   score, and visualized the fit with a scatter plot of the actual data
   overlaid with the polynomial regression curve.
5. **Conclusion** — Summarized key findings, the difference between
   Linear and Polynomial Regression, and an advantage of Polynomial
   Regression for this dataset.

## Results
| Metric | Value |
|--------|-------|
| MAE    | *70635.25* |
| MSE    | *6263853282.86* |
| R²     | *0.8763* |

**Key observations:**
- The degree-3 polynomial curve follows the sharp upward curve in salary
  at higher position levels much better than a straight line could.
- The dataset is very small (10 rows), so an 80/20 split leaves only 2
  points for testing, making the evaluation metrics quite sensitive to
  which points fall in the test set.
- Prediction errors tend to be largest at the highest position levels,
  where salary grows extremely fast and small changes in level cause big
  jumps in salary.

## Conclusion
For this assignment, Polynomial Regression was employed to determine the relationship between an employee's level and their salary. Contrary to Linear Regression that employs one straight line model and would poorly under-fit this data, Polynomial Regression uses an input variable that is raised to higher degrees (level, level², level³). As a result, this model will be able to track the curved pattern of the salary increase for higher level employees. In the case of this particular small dataset, it is clearly visible how much better the curve represents the real points in comparison to the straight line, and the metrics confirm the quality of the fit despite the small number of samples. The main benefit of using Polynomial Regression in this case is the ability to track the curved pattern of salary increase without changing the modeling process entirely.
## How to Run
```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Assignment-3.ipynb
```
