

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from supervised.automl import AutoML


if __name__ == "__main__":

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

    # 4. Configurar o MLJAR
    # O pré-processamento (valores faltantes, texto em número) é feito sozinho.
    # Atenção: se a pasta "resultados_mljar" já existir, ele carrega o treino anterior.
    automl = AutoML(
        mode="Explain",              # modo para entender os dados (gera explicações)
        total_time_limit=120,        # tempo total em segundos
        eval_metric="accuracy",      # métrica usada para dar a nota
        results_path="resultados_mljar",  # pasta onde tudo é salvo
        random_state=42,             # semente para repetir o resultado
    )

    # 5. Treinar (etapas fixas: modelos simples, padrão, ajustes e ensemble)
    automl.fit(X_treino, y_treino)

    # 6. Ver a nota de cada modelo treinado
    # (a acurácia aparece negativa porque o MLJAR sempre minimiza a nota)
    print("\nRanking dos modelos:")
    print(automl.get_leaderboard()[["name", "model_type", "metric_value"]])

    # 7. Prever e avaliar nos dados de teste
    previsoes = automl.predict(X_teste)
    print("\nAcurácia no teste:", round(accuracy_score(y_teste, previsoes), 3))

    # 8. Gráfico: acurácia de cada modelo na validação
    ranking = automl.get_leaderboard()
    ranking["acuracia"] = -ranking["metric_value"]  # volta para o valor positivo
    ranking = ranking.sort_values("acuracia")
    plt.figure(figsize=(8, 4))
    plt.barh(ranking["name"], ranking["acuracia"])
    plt.title("MLJAR: acurácia de cada modelo na validação")
    plt.xlabel("Acurácia")
    plt.xlim(0.5, 1)
    plt.tight_layout()
    plt.savefig("grafico_mljar.png")
    plt.show()

    # 9. Carregar o modelo salvo na pasta de resultados
    modelo = AutoML(results_path="resultados_mljar")
    print("Previsão do modelo carregado:", modelo.predict(X_teste.head(5)))
