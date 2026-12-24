<div align="center">

  <p>─────────────────────── ✦ ───────────────────────</p>

  <h1>꒰ა OASIS Alzheimer MRI Classifier ໒꒱</h1>

  <p>
    <i>Classificador experimental de fatias de ressonância magnética com MobileNetV2 e PyTorch, separação por paciente e auditorias exploratórias com Grad-CAM.</i>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-FFB7C5?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-E6E6FA?style=for-the-badge&logo=pytorch&logoColor=555555" alt="PyTorch" />
    <img src="https://img.shields.io/badge/MobileNetV2-FFD1DC?style=for-the-badge&logo=pytorch&logoColor=white" alt="MobileNetV2" />
    <img src="https://img.shields.io/badge/Grad--CAM-E6E6FA?style=for-the-badge&logo=googlecolab&logoColor=555555" alt="Grad-CAM" />
  </p>

  <p>
    <sub><i>⚠ <b>Aviso ético:</b> Projeto educacional e de portfólio. O modelo não possui validação clínica e não deve ser usado para triagem ou diagnóstico médico.</i></sub>
  </p>
</div>

<br/>

### ✦ Resumo

Pipeline experimental de visão computacional com **MobileNetV2** para classificar fatias de MRI em `NonDemented` e `Demented`. O foco metodológico inclui separação por paciente, avaliação por paciente e auditorias exploratórias de fatores demográficos e mapas Grad-CAM.

Na base atual, `target=1` reúne `MildDemented`, `ModerateDemented` e `VeryMildDemented`; `target=0` corresponde a `NonDemented`. A classificação é experimental e não representa uma avaliação clínica.

### ✦ Dados e divisão

- **Base:** `dataset_filtrado_60mais.csv`, filtrada para pacientes com `Age >= 60` e `CDR` preenchido.
- **Total:** 57.815 imagens — 19.745 `NonDemented` (`target=0`) e 38.070 `Demented` (`target=1`).

| Split | Imagens | `NonDemented` (0) | `Demented` (1) |
| :--- | ---: | ---: | ---: |
| Treino | 38.536 | 12.368 | 26.168 |
| Validação | 6.112 | 2.800 | 3.312 |
| Teste | 13.167 | 4.577 | 8.590 |

- **Separação por paciente:** treino, validação e teste são separados por `patient_id`; na divisão verificada, há 131 pacientes de treino, 24 de validação e 43 de teste, sem sobreposição.
- **Validação:** criada a partir do split de treino usando `GroupShuffleSplit(test_size=0.15)`. A divisão é agrupada por paciente, mas não estratificada por `target`.
- No teste por imagem, prever sempre `Demented` corresponderia a uma acurácia de aproximadamente **65,24%**. Esse baseline por imagem não deve ser confundido com o baseline por paciente.

### ✦ Pipeline atual do notebook

- **Modelo:** MobileNetV2 com pesos pré-treinados; os dois últimos blocos convolucionais e o classificador são ajustados.
- **Treinamento:** `BCEWithLogitsLoss` com ponderação de classe, Adam, até 8 épocas e *early stopping* com paciência 3.
- **Seleção do checkpoint:** AUC de validação agregada por paciente. As probabilidades das fatias de cada paciente são combinadas pela média.
- **Pré-processamento:** recorte aproximado do fundo usando limiar de intensidade `15` e *padding* quadrado. Isso **não é segmentação nem máscara cerebral**.
- **Aumento de dados:** rotação de até `10°` e pequenas translações e alterações de escala. O pipeline atual não usa flips.
- **Avaliação:** as métricas por paciente usam a média das probabilidades das fatias e limiar `0.5`. O conjunto de teste é avaliado após a seleção do checkpoint pela validação.

### ✦ Histórico dos experimentos

Os valores abaixo são registros de experimentos anteriores. Eles não foram revalidados com a base 60+ atual e **não devem ser comparados diretamente com os resultados atuais**.

| Experimento histórico | Configuração registrada | Acurácia | Recall (`Demented`) | AUC | Observação |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **01. Baseline** | Sem tratamento de bordas | 82,20% | 81,00% | 0,8876 | Grad-CAM foi usado para inspeção qualitativa. |
| **02. Crop** | Recorte automático | 79,60% | 70,25% | 0,8835 | Experimento anterior à base filtrada 60+. |
| **03. Padding + rotação** | Recorte, padding e aumento de dados | 74,70% | 63,50% | 0,8347 | Experimento anterior à base filtrada 60+. |
| **04. Fine-tuning histórico** | Data augmentation e fine-tuning | 82,50% | 83,50% | 0,9096 | Resultado histórico; divisão e conjunto não devem ser confundidos com a avaliação atual. |
| **04 (v2). Pipeline 60+ revisado** | MobileNetV2; avaliação por paciente (43 pacientes, média das probabilidades das fatias, limiar 0,5) | **83,72%** | **90,00%** | **0,9543** *(teste por paciente)* | Melhor checkpoint: época 1/8; AUC de validação por paciente: 0,8357. Métricas por imagem: acurácia 70,46%, recall 67,37% e AUC 0,8172. |

Na execução local anterior à revisão do código, foi registrada AUC de validação **0,7714 por imagem**, na época 3. Essa métrica é de outra versão e não corresponde à seleção atual por AUC de validação por paciente.

### ✦ Resultado detalhado do pipeline 60+ revisado

**Teste por paciente** — 43 pacientes; probabilidades das fatias agregadas pela média; limiar `0.5`:

| Métrica | Valor |
| :--- | ---: |
| Acurácia | 83,72% |
| Acurácia balanceada | 84,13% |
| Precisão | 78,26% |
| Recall (`Demented`) | 90,00% |
| F1-score | 83,72% |
| AUC | 0,9543 |

**Teste por imagem** — 13.167 imagens:

| Métrica | Valor |
| :--- | ---: |
| Acurácia | 70,46% |
| Acurácia balanceada | 71,82% |
| Precisão | 84,20% |
| Recall (`Demented`) | 67,37% |
| F1-score | 74,85% |
| AUC | 0,8172 |
| Loss | 0,3344 |

O melhor checkpoint foi selecionado na **época 1**, com AUC de validação por paciente `0,8357`. O *early stopping* encerrou o treino na época 4.

### ✦ Auditoria demográfica e Grad-CAM

No conjunto de teste, com 43 pacientes:

- **AUC somente da idade**, usando a direção direta: `0,4989`.
- **AUC do preditor binário de sexo** (`M=1`, `F=0`): `0,5478`.
- **AUC do modelo por sexo:** F `0,9792` (28 pacientes) e M `0,9286` (15 pacientes).

Os resultados por subgrupo são exploratórios e devem ser interpretados com cautela, especialmente pelo número reduzido de pacientes.

A auditoria Grad-CAM encontrou sobreposição média de **62,31%** entre os pixels do top-20% do mapa e pixels da imagem acima do limiar de intensidade `15`. Essa é uma **heurística de brilho**, não uma máscara anatômica, e não demonstra que o modelo esteja olhando exclusivamente para o cérebro.

O Grad-CAM é uma ferramenta exploratória e qualitativa: não demonstra causalidade nem valida o uso clínico do modelo.

### ✦ Artefatos gerados

Na execução atual:

- O checkpoint foi salvo em `modelo_60mais.pth`.
- As métricas por imagem, por paciente e as auditorias foram salvas em `mobilenetv2_patient_test_metrics.json`.
- A imagem Grad-CAM é salva como `gradcam_test_examples.png` no diretório de trabalho do notebook.

Executar o notebook novamente inicia outro treino e atualiza os artefatos.

### ✦ Como executar

1. **Clone o repositório:**

```bash
git clone https://github.com/Madoard/oasis-alzheimer-mri-classifier.git
```

2. **Instale as dependências:**

```bash
pip install -r requirements.txt
```

3. **Configure os dados:** coloque `dataset_filtrado_60mais.csv` e as pastas de imagens no local esperado pelo notebook. A célula de configuração usa um caminho absoluto do Windows; ajuste `ARCHIVE_DIR` para a pasta correta no seu computador.

4. **Execute o notebook:** abra `0-alzheimer_mri_mobilenetv2.ipynb` no Jupyter ou VS Code e execute as células em ordem.

### ✦ Interface Streamlit

O `streamlit_app.py` não faz inferência do modelo nesta versão: o upload exibe a imagem, mas não gera previsão nem Grad-CAM. A interface não foi alterada nesta revisão e não deve ser descrita como uma aplicação de classificação em tempo real.

### ✦ Limitações

- A base de teste contém 43 pacientes; resultados por subgrupo devem ser interpretados com cautela.
- O recorte por intensidade não é uma máscara anatômica e pode manter regiões que não pertencem ao cérebro.
- Grad-CAM é exploratório e não valida foco cerebral exclusivo.
- Resultados históricos usam experimentos e divisões anteriores e não são diretamente comparáveis ao pipeline 60+.
- O desempenho em uma única divisão não demonstra generalização para outros conjuntos de dados.
- O projeto é exclusivamente educacional e não substitui avaliação clínica.

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
