import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN

# =======================
# Load Dataset
# =======================
df = pd.read_csv("Creditcard_data.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# =======================
# Scaling
# =======================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =======================
# Initial Balancing
# =======================
ros = RandomOverSampler(random_state=42)
X_bal, y_bal = ros.fit_resample(X_scaled, y)

# =======================
# Train Test Split
# =======================
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.3, random_state=42
)

# =======================
# Sampling Techniques
# =======================
samplings = {
    "Sampling1_RandomOver": RandomOverSampler(),
    "Sampling2_RandomUnder": RandomUnderSampler(),
    "Sampling3_SMOTE": SMOTE(),
    "Sampling4_SMOTEENN": SMOTEENN(),
    "Sampling5_None": None
}

# =======================
# Models
# =======================
models = {
    "M1_Logistic": LogisticRegression(max_iter=1000),
    "M2_DecisionTree": DecisionTreeClassifier(),
    "M3_RandomForest": RandomForestClassifier(),
    "M4_SVM": SVC(),
    "M5_NaiveBayes": GaussianNB()
}

# =======================
# Results
# =======================
results = {}

for m_name, model in models.items():
    results[m_name] = {}
    for s_name, sampler in samplings.items():
        
        X_tr, y_tr = X_train, y_train
        
        if sampler:
            X_tr, y_tr = sampler.fit_resample(X_tr, y_tr)
        
        model.fit(X_tr, y_tr)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        
        results[m_name][s_name] = round(acc * 100, 2)

# =======================
# Display Results
# =======================
result_df = pd.DataFrame(results).T
print("\nFinal Accuracy Table:\n")
print(result_df)
