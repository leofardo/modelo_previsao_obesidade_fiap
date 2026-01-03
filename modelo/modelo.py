import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

df = pd.read_csv("./modelo/Obesity.csv")

# Arrendondando colunas (conforme solicitado no dicionário)
round_cols = ["FCVC", "NCP", "CH2O", "FAF", "TUE"]
for c in round_cols:
    df[c] = df[c].round().astype(int)


X = df.drop(columns=["Obesity"])
y = df["Obesity"]


#Encode do target (XGBoost precisa de classes numéricas)
le = LabelEncoder()
y_enc = le.fit_transform(y)

#Pré-processamento: OneHot em categóricas + numéricas passthrough
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

#Train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# Modelo
model = XGBClassifier(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    objective="multi:softprob",
    num_class=len(le.classes_),
    eval_metric="mlogloss",
    n_jobs=4,
    random_state=42,
)

pipe = Pipeline(steps=[("prep", preprocess), ("model", model)])

#Treino
pipe.fit(X_train, y_train)

#Avaliação
pred = pipe.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Acurácia: {acc:.4f}")

# relatório por classe (convertendo de volta pro nome)
print("\nClassification report:")
print(classification_report(y_test, pred, target_names=le.classes_))

#Salvar tudo (pra usar no Streamlit depois)
joblib.dump(
    {"pipeline": pipe, "label_encoder": le, "round_cols": round_cols},
    "obesity_model.joblib"
)

print("\nSalvo em: obesity_model.joblib")


from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    pipe, X_train, y_train, cv=5, scoring="accuracy"
)

print("CV mean:", scores.mean())
print("CV std:", scores.std())


