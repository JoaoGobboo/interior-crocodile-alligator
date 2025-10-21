# pip install kagglehub[pandas-datasets] pandas scikit-learn matplotlib numpy

import argparse
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import kagglehub
from kagglehub import KaggleDatasetAdapter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_HANDLE = "zadafiyabhrami/global-crocodile-species-dataset"
FILE_PATH = "crocodile_dataset.csv"
COUNTRY_COORDINATES: Dict[str, Tuple[float, float]] = {
    "australia": (-25.0, 133.0),
    "belize": (17.19, -88.5),
    "cambodia": (12.5657, 104.9910),
    "cameroon": (3.8480, 11.5021),
    "central_african_republic": (6.6111, 20.9394),
    "chad": (15.4542, 18.7322),
    "colombia": (4.5709, -74.2973),
    "congo_drc": (-4.0383, 21.7587),
    "congo_basin_countries": (0.8, 21.0),
    "costa_rica": (9.7489, -83.7534),
    "cuba": (21.5218, -77.7812),
    "cote_d_ivoire": (7.5400, -5.5471),
    "egypt": (26.8206, 30.8025),
    "gabon": (-0.8037, 11.6094),
    "ghana": (7.9465, -1.0232),
    "guatemala": (15.7835, -90.2308),
    "guinea": (9.9456, -9.6966),
    "india": (20.5937, 78.9629),
    "indonesia": (-0.7893, 113.9213),
    "indonesia_borneo": (0.0, 114.0),
    "indonesia_papua": (-4.2699, 138.0803),
    "iran_historic": (32.4279, 53.6880),
    "kenya": (-0.0236, 37.9062),
    "laos": (19.8563, 102.4955),
    "liberia": (6.4281, -9.4295),
    "malaysia": (4.2105, 101.9758),
    "malaysia_borneo": (4.5, 115.0),
    "mali": (17.5707, -3.9962),
    "mauritania": (21.0079, -10.9408),
    "mexico": (23.6345, -102.5528),
    "nepal": (28.3949, 84.1240),
    "niger": (17.6078, 8.0817),
    "nigeria": (9.0820, 8.6753),
    "pakistan": (30.3753, 69.3451),
    "papua_new_guinea": (-6.314993, 143.95555),
    "philippines": (12.8797, 121.7740),
    "senegal": (14.4974, -14.4524),
    "sierra_leone": (8.4606, -11.7799),
    "south_africa": (-30.5595, 22.9375),
    "sri_lanka": (7.8731, 80.7718),
    "sudan": (12.8628, 30.2176),
    "tanzania": (-6.3690, 34.8888),
    "thailand": (15.8700, 100.9925),
    "usa_florida": (27.6648, -81.5158),
    "uganda": (1.3733, 32.2903),
    "venezuela": (6.4238, -66.5897),
    "vietnam": (14.0583, 108.2772),
}

COUNTRY_COORDINATES.update(
    {
        "congo": COUNTRY_COORDINATES["congo_drc"],
        "indonesia_papua_new_guinea": COUNTRY_COORDINATES["papua_new_guinea"],
        "iran": COUNTRY_COORDINATES["iran_historic"],
        "usa": COUNTRY_COORDINATES["usa_florida"],
    }
)

def to_snake_case(value: str) -> str:
    ascii_str = value.encode("ascii", "ignore").decode("ascii")
    ascii_str = ascii_str.lower()
    ascii_str = re.sub(r"[^a-z0-9]+", "_", ascii_str)
    return re.sub(r"_+", "_", ascii_str).strip("_")


def normalize_country_key(value: str) -> str:
    ascii_str = (value or "").encode("ascii", "ignore").decode("ascii")
    ascii_str = ascii_str.lower()
    ascii_str = re.sub(r"[&/]+", "_", ascii_str)
    ascii_str = re.sub(r"[^a-z0-9]+", "_", ascii_str)
    return re.sub(r"_+", "_", ascii_str).strip("_")


def lookup_coordinates(country: Optional[str]) -> Tuple[float, float]:
    if country is None or (isinstance(country, float) and np.isnan(country)):
        return (np.nan, np.nan)
    key = normalize_country_key(str(country))
    if key in COUNTRY_COORDINATES:
        return COUNTRY_COORDINATES[key]
    simplified = re.sub(r"\(.*?\)", "", str(country)).strip()
    key_simplified = normalize_country_key(simplified)
    return COUNTRY_COORDINATES.get(key_simplified, (np.nan, np.nan))


def find_species_column(df: pd.DataFrame) -> str:
    for column in df.columns:
        if "species" in column.lower():
            return column
    for fallback in ("common_name", "scientific_name"):
        if fallback in df.columns:
            return fallback
    raise ValueError("Nao foi possivel localizar a coluna de especie.")


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: to_snake_case(col) for col in df.columns}
    df = df.rename(columns=renamed)
    df = df.drop_duplicates().reset_index(drop=True)

    for column in ("observed_length_m", "observed_weight_kg"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "date_of_observation" in df.columns:
        df["date_of_observation"] = pd.to_datetime(df["date_of_observation"], errors="coerce")

    if "country_region" in df.columns:
        df["country_region"] = df["country_region"].astype(str).str.strip()
        coords = df["country_region"].apply(lookup_coordinates)
        df["latitude"] = coords.apply(lambda item: item[0])
        df["longitude"] = coords.apply(lambda item: item[1])
    else:
        df["latitude"] = np.nan
        df["longitude"] = np.nan

    return df


def compute_missing_percentages(df: pd.DataFrame) -> pd.Series:
    return df.isna().mean().sort_values(ascending=False) * 100


def format_missing_summary(series: pd.Series, top: int = 5) -> str:
    top_series = series.head(top)
    if top_series.empty or top_series.max() == 0:
        return "Sem nulos relevantes"
    return ", ".join(f"{idx}: {value:.1f}%" for idx, value in top_series.items())

def plot_species_distribution(df: pd.DataFrame, species_col: str, output_path: Path) -> None:
    counts = df[species_col].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(counts.index, counts.values, color="#2A9D8F")
    ax.set_xlabel("Especie")
    ax.set_ylabel("Contagem")
    ax.set_title("Distribuicao de especies")
    ax.tick_params(axis="x", labelrotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_geo_scatter(df: pd.DataFrame, species_col: str, output_path: Path) -> None:
    species = df[species_col].unique()
    cmap = plt.cm.get_cmap("tab20", len(species) if len(species) > 0 else 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, specie in enumerate(species):
        subset = df[df[species_col] == specie]
        ax.scatter(
            subset["longitude"],
            subset["latitude"],
            color=cmap(idx),
            s=30,
            alpha=0.7,
            label=specie,
        )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.3, linestyle="--")
    if len(species) <= 15:
        ax.legend(loc="best", fontsize="small", frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, labels: Iterable[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("Verdadeiro")
    ax.set_xlabel("Predito")
    ax.set_title("Matriz de confusao")

    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            color = "white" if value > thresh else "black"
            ax.text(j, i, value, ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def build_marp(md_path: Path, context: Dict[str, str]) -> None:
    lines = [
        "---",
        "marp: true",
        "theme: default",
        "class: lead",
        "paginate: true",
        "---",
        "",
        "#  Global Crocodile Classifier",
        "### IA para identificacao de especies por geolocalizacao",
        "",
        "---",
        "## Introducao",
        "- Dataset: Global Crocodile Species (Kaggle)",
        "- Objetivo: prever a especie de crocodilo com base na posicao geografica",
        "",
        "---",
        "## Dados e Preparacao",
        "- Registros totais: {{n_registros}}",
        "- Numero de especies: {{n_especies}}",
        "- Principais colunas usadas: {{colunas_usadas}}",
        "- Percentual de nulos (top 5): {{nulos_resumo}}",
        "",
        "---",
        "## Analise Exploratoria",
        "![Distribuicao por especie](species_distribution.png)",
        "![Dispersao geografica](geo_scatter.png)",
        "",
        "---",
        "## Modelo e Resultados",
        "- Algoritmo: KNeighborsClassifier (k=5)",
        "- Acuracia (teste): {{acuracia}}%",
        "- Matriz de confusao:",
        "  ![Matriz de confusao](confusion_matrix.png)",
        "",
        "---",
        "## Conclusoes",
        "- O modelo demonstra {{comentario_desempenho}} com base apenas em latitude/longitude.",
        "- Proximos passos: testar outros algoritmos (RandomForest, XGBoost), enriquecer com variaveis ambientais e de habitat.",
    ]
    output = "\n".join(lines)

    for key, value in context.items():
        output = output.replace(f"{{{{{key}}}}}", str(value))
    md_path.write_text(output, encoding="utf-8")


def try_export_pdf(md_path: Path) -> Optional[Path]:
    pdf_path = md_path.with_suffix(".pdf")
    try:
        subprocess.run(
            ["marp", str(md_path), "--pdf"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return pdf_path if pdf_path.exists() else None
    except FileNotFoundError:
        print("marp-cli nao encontrado; exportacao para PDF e opcional.")
    except subprocess.CalledProcessError as exc:
        print(f"Falha ao gerar PDF com marp-cli (opcional): {exc}")
    return None


def accuracy_comment(accuracy: float) -> str:
    if accuracy >= 0.8:
        return "bom desempenho"
    if accuracy >= 0.6:
        return "desempenho moderado"
    return "desempenho limitado"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Treina um classificador de especies de crocodilo baseado em latitude/longitude"
            " e gera uma apresentacao Marp com os resultados."
        )
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Diretorio onde os arquivos de saida serao gerados.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporcao dos dados separada para teste (0 < valor < 1).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Semente para reproducibilidade.",
    )
    parser.add_argument(
        "--n-neighbors",
        type=int,
        default=5,
        help="Numero de vizinhos utilizados pelo KNN.",
    )
    parser.add_argument(
        "--export-pdf",
        action="store_true",
        help="Tenta exportar o slide em PDF usando marp-cli.",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size deve estar entre 0 e 1.")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        DATASET_HANDLE,
        FILE_PATH,
    )
    print("First 5 records:", df.head())

    df_clean = basic_cleaning(df)
    species_col = find_species_column(df_clean)
    df_clean = df_clean.dropna(subset=[species_col, "latitude", "longitude"]).reset_index(drop=True)

    n_registros = len(df_clean)
    n_especies = df_clean[species_col].nunique()
    species_counts = df_clean[species_col].value_counts()
    print(f"Total de registros apos limpeza: {n_registros}")
    print("Frequencias por especie:\n", species_counts)

    if "country_region" in df_clean.columns:
        top_locations = df_clean["country_region"].value_counts().head(5)
        print("Principais paises/regioes:\n", top_locations)

    missing_percent = compute_missing_percentages(df_clean)
    print("Percentual de nulos (%):\n", missing_percent)

    species_dist_path = output_dir / "species_distribution.png"
    geo_scatter_path = output_dir / "geo_scatter.png"
    confusion_matrix_path = output_dir / "confusion_matrix.png"
    md_path = output_dir / "crocodile_ai_presentation.md"
    pred_samples_path = output_dir / "pred_samples.csv"

    plot_species_distribution(df_clean, species_col, species_dist_path)
    plot_geo_scatter(df_clean, species_col, geo_scatter_path)

    numeric_features = ["latitude", "longitude"]
    categorical_features: List[str] = []
    if "country_region" in df_clean.columns:
        categorical_features.append("country_region")

    feature_columns = numeric_features + categorical_features
    X = df_clean[feature_columns].copy()
    y = df_clean[species_col].copy()

    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeric", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features))

    preprocess = ColumnTransformer(transformers)
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("classifier", KNeighborsClassifier(n_neighbors=args.n_neighbors)),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plot_confusion_matrix(cm, labels, confusion_matrix_path)

    print("Classification report:\n", report)
    print(f"Acuracia de teste: {accuracy * 100:.2f}%")

    pred_samples = X_test.copy()
    pred_samples = pred_samples.assign(y_true=y_test.values, y_pred=y_pred)
    pred_samples[["latitude", "longitude", "y_true", "y_pred"]].head(5).to_csv(pred_samples_path, index=False)

    context = {
        "n_registros": n_registros,
        "n_especies": n_especies,
        "colunas_usadas": ", ".join(feature_columns),
        "nulos_resumo": format_missing_summary(missing_percent),
        "acuracia": f"{accuracy * 100:.2f}",
        "comentario_desempenho": accuracy_comment(accuracy),
    }
    build_marp(md_path, context)

    pdf_path = None
    if args.export_pdf:
        pdf_path = try_export_pdf(md_path)

    print(
        "Resumo final:\n"
        f"  Registros utilizados: {n_registros}\n"
        f"  Especies distintas: {n_especies}\n"
        f"  Acuracia (teste): {accuracy * 100:.2f}%\n"
        f"  Slides (Marp): {md_path}"
    )
    if pdf_path:
        print(f"  PDF gerado: {pdf_path}")
    elif args.export_pdf:
        print("  PDF nao gerado (ver mensagem acima).")


if __name__ == "__main__":
    main()
