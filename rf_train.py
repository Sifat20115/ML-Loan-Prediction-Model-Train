import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
import pickle

# =====================
# Load dataset
# =====================
df = pd.read_csv("Loan_Approval_Prediction_System.csv")

print(df)

# Drop date column
df.drop(columns=["Loan_ID"], inplace=True)

# Mapping for target values, Y=1, N=0
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

# Target and features
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# =====================
# Column split
# =====================
num_cols = X.select_dtypes(include = ['int64','float64']).columns
cat_cols = X.select_dtypes(include = ['object']).columns\

# =====================
# Preprocessing With Pipelining
# =====================
#for numerical features
num_transformer = Pipeline (
    steps = [
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)

#for cateegorical features
cat_transformer = Pipeline(
    steps = [
      ('imputer',SimpleImputer(strategy='most_frequent')),
      ('encoder',OneHotEncoder(handle_unknown='ignore'))
  ]
)

#combine them
preprocessor = ColumnTransformer(
    transformers= [
        ('num',num_transformer,num_cols),
        ('cat',cat_transformer,cat_cols)
    ]
)

# =====================
# Random Forest Model
# =====================
final_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=5,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42
)

# =====================
# Full Pipeline
# =====================
final_model_pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('model', final_model)
    ]
)

# =====================
# Train-test split
# ====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


final_model_pipeline.fit(X_train, y_train)
y_pred = final_model_pipeline.predict(X_test)



cm = confusion_matrix(y_test, y_pred)
print(cm)
# =====================
# Save model (IMPORTANT)
# =====================

with open("Loan_Approval_Prediction_System.pkl", "wb") as f:
    pickle.dump(final_model_pipeline, f)

print("Random Forest pipeline saved as Loan_Approval_Prediction_System.pkl")