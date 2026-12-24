from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


IMAGE_COLUMNS = {"path", "patient_id", "target", "split"}
METADATA_COLUMNS = {"ID", "Age", "M/F", "CDR", "MMSE", "target"}
OUTPUT_COLUMNS = ["path", "patient_id", "target", "split", "Age", "M/F", "CDR", "MMSE"]


def require_columns(frame: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source.name}: colunas ausentes: {sorted(missing)}")


def read_metadata(source: Path, split_name: str) -> pd.DataFrame:
    if not source.is_file():
        raise FileNotFoundError(f"Arquivo de metadados não encontrado: {source}")

    metadata = pd.read_csv(source)
    require_columns(metadata, METADATA_COLUMNS, source)

    if metadata["ID"].isna().any():
        raise ValueError(f"{source.name}: há IDs de pacientes vazios.")

    metadata = metadata.rename(columns={"ID": "patient_id"}).copy()
    metadata["patient_id"] = metadata["patient_id"].astype(str).str.strip()

    if metadata["patient_id"].duplicated().any():
        duplicates = metadata.loc[
            metadata["patient_id"].duplicated(keep=False), "patient_id"
        ].unique()
        raise ValueError(
            f"{source.name}: IDs duplicados, por exemplo: {duplicates[:5].tolist()}"
        )

    metadata["Age"] = pd.to_numeric(metadata["Age"], errors="coerce")
    metadata["CDR"] = pd.to_numeric(metadata["CDR"], errors="coerce")
    metadata["target"] = pd.to_numeric(metadata["target"], errors="coerce")

    if metadata["target"].isna().any() or not metadata["target"].isin([0, 1]).all():
        raise ValueError(f"{source.name}: target precisa conter somente 0 ou 1.")

    metadata["target"] = metadata["target"].astype(int)
    metadata["metadata_split"] = split_name

    return metadata[
        ["patient_id", "M/F", "Age", "CDR", "MMSE", "target", "metadata_split"]
    ]


def resolve_image_path(value: str, images_root: Path) -> Path:
    normalized = str(value).strip().replace("\\", "/")
    path = Path(normalized)
    return path if path.is_absolute() else images_root / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Gera dataset_filtrado_60mais.csv a partir do índice de imagens "
            "e dos metadados de treino/teste."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Pasta com os CSVs de entrada e, por padrão, as imagens.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        help="Pasta-base das imagens; por padrão, usa --root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Caminho do CSV de saída; por padrão, usa --root/dataset_filtrado_60mais.csv.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permite substituir o arquivo de saída se ele já existir.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    images_root = (args.images_root or root).resolve()
    images_csv = root / "dataset_imagens_limpo.csv"
    train_metadata_csv = root / "treino_limpo.csv"
    test_metadata_csv = root / "teste_limpo.csv"
    output_csv = (args.output or root / "dataset_filtrado_60mais.csv").resolve()

    if not images_csv.is_file():
        raise FileNotFoundError(
            f"{images_csv} não encontrado. Execute mapear_imagens.py primeiro."
        )

    images = pd.read_csv(images_csv)
    require_columns(images, IMAGE_COLUMNS, images_csv)

    if images["path"].isna().any() or images["patient_id"].isna().any():
        raise ValueError(f"{images_csv.name}: há caminhos ou IDs vazios.")

    images["patient_id"] = images["patient_id"].astype(str).str.strip()
    images["split"] = images["split"].astype(str).str.lower().str.strip()
    images["target"] = pd.to_numeric(images["target"], errors="coerce")

    if images["target"].isna().any() or not images["target"].isin([0, 1]).all():
        raise ValueError(f"{images_csv.name}: target precisa conter somente 0 ou 1.")

    images["target"] = images["target"].astype(int)

    if not images["split"].isin(["train", "test"]).all():
        raise ValueError(f"{images_csv.name}: split deve ser 'train' ou 'test'.")

    if images["path"].duplicated().any():
        raise ValueError(f"{images_csv.name}: há caminhos de imagem duplicados.")

    train_metadata = read_metadata(train_metadata_csv, "train")
    test_metadata = read_metadata(test_metadata_csv, "test")

    overlap = set(train_metadata["patient_id"]) & set(test_metadata["patient_id"])
    if overlap:
        raise ValueError(
            f"Há {len(overlap)} pacientes em treino e teste ao mesmo tempo."
        )

    metadata = pd.concat([train_metadata, test_metadata], ignore_index=True)

    merged = images.merge(
        metadata,
        on="patient_id",
        how="left",
        validate="many_to_one",
        indicator=True,
        suffixes=("_image", "_metadata"),
    )

    unmatched = merged["_merge"] != "both"
    if unmatched.any():
        examples = merged.loc[unmatched, "patient_id"].drop_duplicates().head(5).tolist()
        raise ValueError(
            f"{int(unmatched.sum())} imagens sem metadados correspondentes. "
            f"Exemplos de patient_id: {examples}"
        )

    split_mismatch = merged["split"] != merged["metadata_split"]
    if split_mismatch.any():
        raise ValueError(
            f"{int(split_mismatch.sum())} imagens têm split diferente dos metadados."
        )

    target_mismatch = merged["target_image"] != merged["target_metadata"]
    if target_mismatch.any():
        raise ValueError(
            f"{int(target_mismatch.sum())} imagens têm target diferente dos metadados."
        )

    split_counts = merged.groupby("patient_id")["split"].nunique()
    if (split_counts > 1).any():
        raise ValueError("Há pacientes distribuídos entre mais de um split.")

    filtered = merged.loc[
        (merged["Age"] >= 60) & merged["CDR"].notna()
    ].copy()

    if filtered.empty:
        raise ValueError("Nenhuma imagem atende aos filtros Age >= 60 e CDR preenchido.")

    filtered["target"] = filtered["target_image"].astype(int)
    filtered = filtered[OUTPUT_COLUMNS].reset_index(drop=True)

    if set(filtered["target"].unique()) != {0, 1}:
        raise ValueError("O dataset filtrado precisa conter as duas classes.")

    missing_images = [
        path
        for path in filtered["path"]
        if not resolve_image_path(path, images_root).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} imagens do dataset filtrado não foram encontradas. "
            f"Exemplos: {missing_images[:5]}"
        )

    if output_csv.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_csv} já existe. Use --overwrite para substituí-lo."
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_csv, index=False, encoding="utf-8")

    print(f"Dataset salvo em: {output_csv}")
    print(f"Total de imagens: {len(filtered):,}")
    print(f"Pacientes únicos: {filtered['patient_id'].nunique():,}")
    print("\nImagens por split e target:")
    print(
        filtered.groupby(["split", "target"])
        .size()
        .unstack(fill_value=0)
        .to_string()
    )


if __name__ == "__main__":
    main()
