# =====================================================================
# 1. IMPORTING REQUIRED LIBRARIES
# =====================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Graphics and Visualization Settings
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 5)

# =====================================================================
# 2. LOADING THE DATASET (PATH CONFIGURATION)
# =====================================================================
# If using Google Colab, upload your file and use the following path:
csv_path = '/content/Salary_Data.csv'

# Dynamic Path Detection: Checks Google Colab, Kaggle, and Local directories
try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    try:
        import glob
        all_csv = glob.glob('/kaggle/input/**/*.csv', recursive=True)
        df = pd.read_csv(all_csv[0])
    except:
        # Fallback to current working directory if paths above fail
        df = pd.read_csv('Salary_Data.csv')

print("✅ Dataset loaded successfully!")
print(f"Total Rows and Columns: {df.shape}")

# =====================================================================
# COLUMNS CLEANING: Handling Kaggle Dataset Schema inconsistencies
# =====================================================================
# Stripping white spaces from column names to prevent key errors
df.columns = df.columns.str.strip() 

# Dropping missing/null values to avoid training exceptions
df = df.dropna()

print("\n--- First 5 Rows of the Dataset ---")
print(df.head())

# =====================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA - VISUALIZATIONS)
# =====================================================================
print("\n--- Generating Visualizations... ---")

# Graph 1: Relationship between Experience and Salary
# Handling dynamic column naming conventions
exp_col = 'Years of Experience' if 'Years of Experience' in df.columns else 'Years_of_Experience'
salary_col = 'Salary'

plt.figure()
sns.regplot(data=df, x=exp_col, y=salary_col, scatter_kws={'alpha':0.4}, line_kws={'color':'red'})
plt.title('Experience vs Salary Trend')
plt.show()

# Graph 2: Distribution of Salary by Education Level
edu_col = 'Education Level' if 'Education Level' in df.columns else 'Education'
if edu_col in df.columns:
    plt.figure()
    sns.boxplot(data=df, x=edu_col, y=salary_col, palette='Set2')
    plt.title('Salary by Education Level')
    plt.show()

# =====================================================================
# 4. DATA PREPROCESSING & MACHINE LEARNING PIPELINE
# =====================================================================
# Splitting Features (X) and Target variable (y)
X = df.drop(salary_col, axis=1)
y = df[salary_col]

# Splitting dataset into Training set (80%) and Testing set (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Automatically detecting categorical (text) columns for encoding
categorical_features = list(X.select_dtypes(include=['object']).columns)
print(f"\nCategorical columns identified for encoding: {categorical_features}")

# Setting up OneHotEncoder to convert text categories into numerical metrics
categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')

# Mapping preprocessing application to specific columns
preprocessor = ColumnTransformer(
    transformers=[('cat', categorical_transformer, categorical_features)], 
    remainder='passthrough'
)

# =====================================================================
# 5. MODEL TRAINING & PERFORMANCE EVALUATION
# =====================================================================
# Wrapping Preprocessor and Random Forest Regressor inside a Pipeline
rf_model = Pipeline(steps=[('preprocessor', preprocessor), 
                           ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])

# Training the model on training data splits
rf_model.fit(X_train, y_train)

# Generating predictions on unseen test split data
rf_pred = rf_model.predict(X_test)

# Computing Evaluation Metrics
rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
r2 = r2_score(y_test, rf_pred)

print("\n" + "="*40)
print("🎯 MACHINE LEARNING MODEL PERFORMANCE 🎯")
print("="*40)
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Model Accuracy (R-squared Score): {r2*100:.2f}%")
print("="*40)

# =====================================================================
# 6. LIVE INTERACTIVE USER INPUT PREDICTION SYSTEM
# =====================================================================
print("\n🤖 Live Salary Prediction System is Active... 🤖")

def predict_custom_salary():
    try:
        # Dynamically request inputs based on dataset feature columns
        inputs = {}
        for col in X.columns:
            val = input(f"Enter {col}: ")
            # Standardizing data types to match feature expectations
            if X[col].dtype in [np.int64, np.float64]:
                inputs[col] = float(val) if '.' in val else int(val)
            else:
                inputs[col] = val.strip()
        
        # Packaging user data into a DataFrame format
        user_df = pd.DataFrame([inputs])
        predicted = rf_model.predict(user_df)[0]
        print(f"\n🎉 Estimated Annual Salary for this profile: {predicted:,.2f}")
    except Exception as e:
        print(f"❌ Input validation failed! Please verify values. Error: {e}")

# Executing the live user testing interactive interface
predict_custom_salary()
