# Interior Crocodile Alligator

Pipeline completo para treinar um classificador simples de espécies de crocodilos usando dados geográficos e gerar uma apresentação em Marp com os resultados.

## Visão geral
- **Dataset**: [Global Crocodile Species Dataset (Kaggle)](https://www.kaggle.com/datasets/zadafiyabhrami/global-crocodile-species-dataset)
- **Tarefa**: prever a espécie com base em latitude/longitude (com país opcional)
- **Modelo base**: `KNeighborsClassifier (k=5)` com padronização das features numéricas
- **Relatórios**: gráficos em PNG, amostras de predição em CSV e slides Marp em Markdown

## Estrutura do repositório
```
├─ csv/                     # artefatos tabulares (ex.: pred_samples.csv)
├─ images/                  # figuras geradas pelo script (para referência)          # pasta usada pelos slides Marp
├─ crocodile_ai_presentation.md  # apresentação em Marp com HTML embutido
├─ train_crocodile_model.py # script principal (treino + EDA + relatórios)
├─ requirements.txt         # dependências mínimas
└─ README.md
```

## Pré-requisitos
- Python 3.10+
- Credenciais do Kaggle configuradas para uso com `kagglehub`
- Dependências listadas em `requirements.txt`
- (Opcional) [marp-cli](https://github.com/marp-team/marp-cli) para exportar os slides em PDF

Instale os pacotes com:
```bash
pip install -r requirements.txt
```

## Como executar
1. Execute o script principal:
   ```bash
   python train_crocodile_model.py \
       --output-dir . \
       --test-size 0.2 \
       --random-state 42 \
       --n-neighbors 5 \
       --export-pdf  # opcional, exige marp-cli
   ```
   - O argumento `--output-dir` controla onde os artefatos serão gravados (por padrão, no diretório atual).
   - Ajuste `--test-size` e `--n-neighbors` conforme necessário.

2. Artefatos gerados (quando `--output-dir .`):
   - `imagens/species_distribution.png`
   - `imagens/geo_scatter.png`
   - `imagens/confusion_matrix.png`
   - `csv/pred_samples.csv`
   - `crocodile_ai_presentation.md` (e `crocodile_ai_presentation.pdf` se `--export-pdf` for usado)
