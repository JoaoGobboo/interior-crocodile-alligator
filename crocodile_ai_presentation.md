---
marp: true
theme: default
class: lead
paginate: true
---

#  Global Crocodile Classifier
### IA para identificacao de especies por geolocalizacao

---
## Introducao
- Dataset: Global Crocodile Species (Kaggle)
- Objetivo: prever a especie de crocodilo com base na posicao geografica

---
## Dados e Preparacao
- Registros totais: 978
- Numero de especies: 18
- Principais colunas usadas: latitude, longitude, country_region
- Percentual de nulos (top 5): Sem nulos relevantes

---
## Analise Exploratoria
![Distribuicao por especie](/images/species_distribution.png)

---
## Analise Exploratoria
![Dispersao geografica](/images/geo_scatter.png)

---
## Modelo e Resultados
- Algoritmo: KNeighborsClassifier (k=5)
- Acuracia (teste): 79.08%
- Matriz de confusao:

---
## Modelo e Resultados
![Matriz de confusao](/images/confusion_matrix.png)

---
## Conclusoes
- O modelo demonstra desempenho moderado com base apenas em latitude/longitude.
- Proximos passos: testar outros algoritmos (RandomForest, XGBoost), enriquecer com variaveis ambientais e de habitat.