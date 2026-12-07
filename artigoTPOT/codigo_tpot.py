# TPOT com o dataset do Titanic
# Objetivo: prever se o passageiro sobreviveu (Survived = 1) ou não (Survived = 0)

import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tpot import TPOTClassifier


if __name__ == "__main__":  # necessário no Windows por causa do Dask

    # Faz o código achar o titanic.csv na pasta dele, de onde quer que seja rodado
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # 1. Carregar os dados
    dados = pd.read_csv("titanic.csv")

    # 2. Escolher as colunas (tirando as que não ajudam: nome, bilhete, cabine e id)
    X = dados[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]
    y = dados["Survived"]

    # 3. Separar 20% dos dados para o teste final
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 4. Configurar o TPOT
    tpot = TPOTClassifier(
        search_space="linear",   # pipeline: normalização -> seleção -> criação de features -> modelo
        scorers=["accuracy"],    # métrica usada para dar a nota
        cv=5,                    # validação cruzada com 5 partes
        max_time_mins=5,         # tempo total da busca
        max_eval_time_mins=1,    # tempo máximo por pipeline
        preprocessing=True,      # preenche valores faltantes e faz one-hot nas colunas de texto
        n_jobs=1,                # núcleos do processador
        random_state=42,         # semente para repetir o resultado
        verbose=2,
    )

    # 5. Treinar (a programação genética evolui os pipelines)
    tpot.fit(X_treino, y_treino)

    # 6. Ver o melhor pipeline encontrado
    print("\nMelhor pipeline:")
    print(tpot.fitted_pipeline_)

    # 7. Prever e avaliar nos dados de teste
    previsoes = tpot.predict(X_teste)
    print("\nAcurácia no teste:", round(accuracy_score(y_teste, previsoes), 3))

    # 8. Gráfico: melhor nota encontrada em cada geração
    avaliados = tpot.evaluated_individuals
    melhor_por_geracao = avaliados.groupby("Generation")["accuracy_score"].max().cummax()
    plt.figure(figsize=(8, 4))
    plt.plot(melhor_por_geracao.index, melhor_por_geracao.values, marker="o")
    plt.title("TPOT: evolução da melhor acurácia por geração")
    plt.xlabel("Geração")
    plt.xticks(melhor_por_geracao.index)
    plt.ylabel("Acurácia na validação cruzada")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("grafico_tpot.png")
    plt.show()

    # 9. Salvar e carregar o modelo
    joblib.dump(tpot.fitted_pipeline_, "modelo_tpot.pkl")
    modelo = joblib.load("modelo_tpot.pkl")
    print("Previsão do modelo carregado:", modelo.predict(X_teste.head(5)))
