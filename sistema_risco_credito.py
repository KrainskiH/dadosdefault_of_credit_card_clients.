import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("default_of_credit_card_clients.csv", sep=";")
df.columns = df.columns.str.strip()

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].astype(str).str.strip()

target = "default payment next month"

print("distribuição da variável alvo:")
print(df[target].value_counts())
print(df[target].value_counts(normalize=True))

X = df.drop(columns=[target])
y = df[target]

colunas_cat = X.select_dtypes(include=["object"]).columns.tolist()
colunas_num = X.select_dtypes(exclude=["object"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

preprocessamento = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore"), colunas_cat),
    ("num", StandardScaler(), colunas_num)
])

modelos = {
    "Regressão Logística": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
        min_samples_leaf=3,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

resultados = []
pipelines_treinados = {}

for nome, modelo in modelos.items():
    print(f"\ntreinando: {nome}")

    pipe = Pipeline(steps=[
        ("pre", preprocessamento),
        ("modelo", modelo)
    ])

    pipe.fit(X_train, y_train)
    pipelines_treinados[nome] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    resultados.append({
        "Modelo": nome,
        "Acurácia": accuracy_score(y_test, y_pred),
        "Precisão": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })

    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

# ordenando por ROC-AUC — faz mais sentido pra problema de risco de crédito
# do que acurácia, que pode enganar com classes desbalanceadas
df_resultados = pd.DataFrame(resultados).sort_values("ROC-AUC", ascending=False)
print(df_resultados)

melhor_nome = df_resultados.iloc[0]["Modelo"]
melhor_pipeline = pipelines_treinados[melhor_nome]
print(f"\nmelhor modelo: {melhor_nome}")


def classificar_risco(prob):
    if prob < 0.30:
        return "Baixo risco"
    elif prob < 0.60:
        return "Médio risco"
    return "Alto risco"


def inferir_risco_cliente(dados_cliente: dict) -> dict:
    cliente_df = pd.DataFrame([dados_cliente])

    probs = melhor_pipeline.predict_proba(cliente_df)[0]
    pred = melhor_pipeline.predict(cliente_df)[0]

    return {
        "classe_prevista": int(pred),
        "risco": classificar_risco(probs[1]),
        "probabilidade_nao_inadimplente": round(probs[0], 4),
        "probabilidade_inadimplente": round(probs[1], 4),
        "score_risco": round(probs[1] * 100, 2)
    }


# cliente de teste baseado no primeiro registro do dataset original
cliente_exemplo = {
    "LIMIT_BAL": 20000,
    "SEX": "M",
    "EDUCATION": "Middle School",
    "MARRIAGE": "Married",
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0
}

resultado = inferir_risco_cliente(cliente_exemplo)

print(f"\nclasse prevista: {resultado['classe_prevista']}")
print(f"risco: {resultado['risco']}")
print(f"prob. não inadimplente: {resultado['probabilidade_nao_inadimplente']}")
print(f"prob. inadimplente:     {resultado['probabilidade_inadimplente']}")
print(f"score de risco: {resultado['score_risco']}%")
