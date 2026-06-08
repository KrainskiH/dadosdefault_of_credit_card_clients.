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

for coluna in df.select_dtypes(include=["object"]).columns:
    df[coluna] = df[coluna].astype(str).str.strip()


print("\nDistribuição da variável alvo:")
print(df["default payment next month"].value_counts())
print(df["default payment next month"].value_counts(normalize=True))


target = "default payment next month"

X = df.drop(columns=[target])
y = df[target]

colunas_categoricas = X.select_dtypes(include=["object"]).columns.tolist()
colunas_numericas = X.select_dtypes(exclude=["object"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

preprocessamento = ColumnTransformer(
    transformers=[
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), colunas_categoricas),
        ("numericas", StandardScaler(), colunas_numericas)
    ]
)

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

    print(f"Treinando modelo: {nome}")


    pipeline = Pipeline(
        steps=[
            ("preprocessamento", preprocessamento),
            ("modelo", modelo)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acuracia = accuracy_score(y_test, y_pred)
    precisao = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    resultados.append({
        "Modelo": nome,
        "Acurácia": acuracia,
        "Precisão": precisao,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    pipelines_treinados[nome] = pipeline

    print(f"Acurácia: {acuracia:.4f}")
    print(f"Precisão: {precisao:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    print("\nMatriz de confusão:")
    print(confusion_matrix(y_test, y_pred))

    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred))


df_resultados = pd.DataFrame(resultados)

# Para risco de inadimplência, ROC-AUC é uma boa métrica de escolha,
# pois avalia a capacidade do modelo separar clientes bons e ruins.
df_resultados = df_resultados.sort_values(by="ROC-AUC", ascending=False)

print("COMPARAÇÃO FINAL DOS MODELOS")
print(df_resultados)


melhor_nome = df_resultados.iloc[0]["Modelo"]
melhor_modelo = pipelines_treinados[melhor_nome]

print("\nMelhor modelo selecionado:")
print(melhor_nome)

def classificar_risco(probabilidade_inadimplencia):
    """
    Classifica o risco com base na probabilidade de inadimplência.
    """

    if probabilidade_inadimplencia < 0.30:
        return "Baixo risco"

    elif probabilidade_inadimplencia < 0.60:
        return "Médio risco"

    else:
        return "Alto risco"

def inferir_risco_cliente(dados_cliente):
    """
    Recebe os dados de um cliente em formato de dicionário,
    calcula a probabilidade de inadimplência
    e retorna a classificação de risco.
    """

    cliente_df = pd.DataFrame([dados_cliente])

    probabilidade = melhor_modelo.predict_proba(cliente_df)[0]

    prob_nao_inadimplente = probabilidade[0]
    prob_inadimplente = probabilidade[1]

    predicao = melhor_modelo.predict(cliente_df)[0]

    risco = classificar_risco(prob_inadimplente)

    resultado = {
        "classe_prevista": int(predicao),
        "risco": risco,
        "probabilidade_nao_inadimplente": round(prob_nao_inadimplente, 4),
        "probabilidade_inadimplente": round(prob_inadimplente, 4),
        "score_risco": round(prob_inadimplente * 100, 2)
    }

    return resultado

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

resultado_cliente = inferir_risco_cliente(cliente_exemplo)

print("RESULTADO DA INFERÊNCIA")

print("Classe prevista:")
print(resultado_cliente["classe_prevista"])

print("\nRisco:")
print(resultado_cliente["risco"])

print("\nDistribuição de probabilidade:")
print(f"Não inadimplente: {resultado_cliente['probabilidade_nao_inadimplente']}")
print(f"Inadimplente: {resultado_cliente['probabilidade_inadimplente']}")

print("\nScore de risco:")
print(f"{resultado_cliente['score_risco']}%")