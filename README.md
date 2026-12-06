# Iris ML: um projeto pequeno de MLOps

Classificador **supervisionado** que prevê a espécie de uma flor a partir de quatro medidas. O projeto registra o dataset, o código, o modelo treinado e as métricas no Git, e repete o treinamento automaticamente no GitHub Actions.

## Dataset

O CSV em `data/iris.csv` contém 150 observações e quatro medidas em centímetros. Fonte: [Iris, UCI Machine Learning Repository](https://doi.org/10.24432/C56C76), de R. A. Fisher. Licença **CC BY 4.0**; a atribuição está em [`data/DATASET.md`](data/DATASET.md).

## Executar localmente

Requer Python 3.10 ou superior. No Windows, abra o PowerShell nesta pasta e rode:

```powershell
.\run.ps1
```

O script usa a pasta onde ele está, então funciona mesmo que você mude o nome ou o local da pasta do projeto. Na primeira execução ele cria `.venv`, instala as dependências e treina o modelo. Para também fazer uma predição de exemplo, rode `.\run.ps1 -Predict`.

Se preferir configurar manualmente:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\iris_ml\train.py
.\.venv\Scripts\python.exe src\iris_ml\predict.py 5.1 3.5 1.4 0.2
```

O treinamento grava `models/iris_model.joblib` e `reports/metrics.json`. O relatório inclui acurácia, matriz de confusão, métricas por classe, versão do scikit-learn, semente e SHA-256 do dataset.

## MLOps neste projeto

- **Rastreabilidade:** código, dados, modelo e métricas ficam versionados; o relatório identifica a versão do dado por SHA-256.
- **Reprodutibilidade:** divisão estratificada e sementes fixas; pré-processamento e classificador são salvos juntos em um pipeline.
- **Automação:** GitHub Actions reinstala dependências, treina em cada push e publica modelo e métricas como artefato da execução.
- **Inferência:** o módulo `iris_ml.predict` carrega o artefato e prevê uma espécie para quatro medidas.

## Reproduzir o resultado

```bash
python src/iris_ml/train.py
```

A divisão de treino/teste e as previsões são determinísticas para a mesma versão das dependências. O horário no relatório muda a cada execução.

