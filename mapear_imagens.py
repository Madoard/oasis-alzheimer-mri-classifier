import re
from pathlib import Path
import pandas as pd

# 1. Carrega os CSVs limpos (já separados por paciente)
treino = pd.read_csv("treino_limpo.csv")
teste = pd.read_csv("teste_limpo.csv")

# Pega automaticamente o nome da primeira coluna (ID do paciente)
col_id = treino.columns[0]

# Checagem obrigatória de vazamento entre treino e teste
ids_treino = set(treino[col_id])
ids_teste = set(teste[col_id])
em_comum = ids_treino & ids_teste

assert len(em_comum) == 0, f"ERRO: {len(em_comum)} pacientes em comum entre treino e teste!"

# Dicionário rápido: paciente -> (target, split)
mapa_pacientes = {}
for _, row in treino.iterrows():
    mapa_pacientes[row[col_id]] = (row["target"], "train")
for _, row in teste.iterrows():
    mapa_pacientes[row[col_id]] = (row["target"], "test")

# 2. Varre todas as imagens e extrai o ID OAS1_XXXX_MRX do nome do arquivo
padrao_id = re.compile(r"(OAS1_\d{4}_MR\d+)")
raiz = Path(".")

registros = []
nao_encontrados = 0

for img_path in raiz.rglob("*.jpg"):
    match = padrao_id.search(img_path.name)
    if match:
        pid = match.group(1)
        if pid in mapa_pacientes:
            target, split = mapa_pacientes[pid]
            registros.append({
                "path": str(img_path),
                "patient_id": pid,
                "target": target,
                "split": split
            })
        else:
            nao_encontrados += 1

df_imgs = pd.DataFrame(registros)

print("=== MAPEAMENTO CONCLUÍDO ===")
print(f"Total de imagens mapeadas: {len(df_imgs)}")
print(f"Imagens sem ID no CSV: {nao_encontrados}")
print(f"Pacientes únicos — treino: {len(ids_treino)} | teste: {len(ids_teste)}")
print(f"Pacientes em comum entre treino e teste: {len(em_comum)}")
print("\nQuantidade de imagens por split e classe:")
print(df_imgs.groupby(["split", "target"]).size())

# Salva o índice mestre de imagens para o treinamento
df_imgs.to_csv("dataset_imagens_limpo.csv", index=False)
print("\nArquivo 'dataset_imagens_limpo.csv' salvo com sucesso!")
