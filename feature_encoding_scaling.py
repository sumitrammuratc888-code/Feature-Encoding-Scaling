import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.datasets import fetch_openml
import warnings
warnings.filterwarnings('ignore')

print("Step 1: Downloading dataset from OpenML server... (Please wait 10-15 seconds)")
# Using OpenML as it is much more stable than direct UCI links
adult = fetch_openml(name='adult', version=2, as_frame=True, parser='auto')
df = adult.frame

# Selecting specific columns to keep it clean and dropping missing values
columns_to_keep = ['age', 'workclass', 'education', 'sex', 'hours-per-week']
df = df[columns_to_keep].dropna()

print("Data loaded successfully! Total rows:", len(df))

# Step 2: Variable Identification
# Nominal: 'sex', 'workclass' (no strict order)
# Ordinal: 'education' (has an order: high school -> bachelors -> masters)

# Step 3: LABEL ENCODING (For Ordinal Data)
print("\nStep 3: Applying Label Encoding on 'education'...")
le = LabelEncoder()
df['education_encoded'] = le.fit_transform(df['education'])

# Step 4: ONE-HOT ENCODING (For Nominal Data)
# drop_first=True is used here strictly to avoid the DUMMY VARIABLE TRAP
print("Step 4: Applying One-Hot Encoding on 'sex' and 'workclass'...")
df = pd.get_dummies(df, columns=['sex', 'workclass'], drop_first=True)

# Step 5: FEATURE SCALING
print("Step 5: Applying StandardScaler and MinMaxScaler...")
scaler_standard = StandardScaler()
scaler_minmax = MinMaxScaler()

# Convert to numeric in case OpenML loads them as categorical dtype
df['age'] = pd.to_numeric(df['age'], errors='coerce')
df['hours-per-week'] = pd.to_numeric(df['hours-per-week'], errors='coerce')
df.dropna(subset=['age', 'hours-per-week'], inplace=True)

# Reshaping is needed as scaling expects 2D arrays
df['age_standard_scaled'] = scaler_standard.fit_transform(df[['age']])
df['hours_minmax_scaled'] = scaler_minmax.fit_transform(df[['hours-per-week']])

# Step 6: VISUALIZATION
print("\nStep 6: Generating Visualizations... (Check your screen for the popup window)")

# Compatible with all Matplotlib versions
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    plt.style.use('seaborn-whitegrid')

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Age Original
sns.histplot(df['age'], ax=axes[0, 0], color='skyblue', kde=True, bins=30)
axes[0, 0].set_title('Age - Original (Before Scaling)')

# Plot 2: Age Standardized
sns.histplot(df['age_standard_scaled'], ax=axes[0, 1], color='darkblue', kde=True, bins=30)
axes[0, 1].set_title('Age - Standard Scaled (Mean=0, Std=1)')

# Plot 3: Hours-per-week Original
sns.histplot(df['hours-per-week'], ax=axes[1, 0], color='lightgreen', kde=True, bins=30)
axes[1, 0].set_title('Hours per week - Original')

# Plot 4: Hours-per-week MinMax Scaled
sns.histplot(df['hours_minmax_scaled'], ax=axes[1, 1], color='darkgreen', kde=True, bins=30)
axes[1, 1].set_title('Hours per week - MinMax Scaled (0 to 1)')

plt.tight_layout()
plt.savefig('scaling_visualization.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nTask Completed! You can now take a screenshot of the graphs for your GitHub submission.")
