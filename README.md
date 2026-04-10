# Feature-Encoding-Scaling
# Edutech Solution AI & ML Internship - Task 4

## Project Title: Feature Encoding & Scaling

### 🎯 Objective
To convert categorical features into numerical formats and bring all numerical features to a similar scale for better Machine Learning model performance.

### 🛠️ Tools & Libraries Used
* Python
* Pandas
* Scikit-Learn
* Matplotlib & Seaborn

### 📊 Dataset
* *Adult Census Income Dataset* (Loaded via sklearn.datasets.fetch_openml)

### 🚀 Steps Performed
1. *Data Loading:* Fetched the real dataset and handled missing values by dropping them.
2. *Variable Identification:* Identified nominal variables (sex, workclass) and ordinal variables (education).
3. *Label Encoding:* Applied LabelEncoder from Scikit-Learn to the ordinal education column.
4. *One-Hot Encoding:* Applied pd.get_dummies() to nominal features (sex, workclass). Used the drop_first=True parameter to strictly avoid the *Dummy Variable Trap*.
5. *Feature Scaling:* * Applied StandardScaler (Standardization) to the age feature.
   * Applied MinMaxScaler (Normalization) to the hours-per-week feature.
6. *Data Visualization:* Plotted the distributions of the numerical features before and after scaling using Seaborn histograms to compare the results. The visualizations clearly show that scaling changes the range of the data without altering its underlying distribution shape.

---

### 💡 Interview Questions & Answers

*Q1. Difference between Label Encoding and One-Hot Encoding?*
* *Answer:* Label Encoding is used for Ordinal data (where order matters, e.g., Education Level) and assigns an integer to each category. One-Hot Encoding is used for Nominal data (where order doesn't matter, e.g., Gender) and creates separate binary columns (0 or 1) for each category to prevent the model from assuming any false mathematical ranking.

*Q2. When should you use Standardization vs Normalization?*
* *Answer:* Use Standardization (StandardScaler) when the data follows a normal/Gaussian distribution or when there are outliers. Use Normalization (MinMaxScaler) when the data does not follow a normal distribution or when an algorithm strictly requires values between 0 and 1 (like Neural Networks or Image processing).

*Q3. What is the Dummy Variable Trap?*
* *Answer:* It is a scenario in One-Hot Encoding where the newly created dummy variables are highly correlated with each other (multicollinearity). This can negatively impact models like Linear Regression. We avoid it by dropping one of the dummy columns (e.g., using drop_first=True in Pandas).

*Q4. Why do distance-based algorithms (like KNN) require scaling?*
* *Answer:* Distance-based algorithms calculate the distance between data points. If one feature has a very large range (e.g., Salary in thousands) and another has a small range (e.g., Age in tens), the larger feature will completely dominate the distance calculation. Scaling ensures all features contribute equally to the model.

*Q5. Can we apply One-Hot Encoding to high-cardinality features?*
* *Answer:* It is generally not recommended. If a feature has hundreds of unique categories (high cardinality, e.g., Zip Codes), One-Hot Encoding will create hundreds of new columns. This leads to the "Curse of Dimensionality," making the
*
