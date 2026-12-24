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

## ✦ Objetivo

Explorar a classificação binária de fatias de MRI do OASIS usando **MobileNetV2**, com atenção especial a vazamento de dados entre pacientes, confundidores demográficos e atalhos visuais.

Na base atual, `target=0` corresponde a `NonDemented`. `target=1` reúne `MildDemented`, `ModerateDemented` e `VeryMildDemented`. A tarefa classifica imagens/fatias; não é diagnóstico clínico.

## ✦ Linha do tempo dos experimentos

### 1. Baseline inicial no Colab

O fluxo começou no Colab com `dataset_colab.csv` e uma amostra de trabalho registrada como **4.000 imagens de treino e 1.000 de teste**, sendo 600 `NonDemented` e 400 `Demented`.

Foi usado MobileNetV2 pré-treinado, inicialmente com a base congelada e a camada final ajustada, `BCEWithLogitsLoss`, Adam, *batch size* 32 e três épocas. Os resultados registrados para esse experimento foram:

| Métrica | Valor registrado |
| :--- | ---: |
| Acurácia | 82,20% |
| Recall (`Demented`) | 81,00% |
| AUC | 0,8876 |

Esses números são históricos e pertencem àquele conjunto e execução; não são comparáveis diretamente com a avaliação atual por paciente na base 60+.

### 2. Primeira auditoria Grad-CAM

A primeira tentativa de Grad-CAM teve um problema com o cálculo de gradientes na rede congelada. A visualização foi ajustada para permitir gradientes durante a inferência.

Nos mapas daquele experimento, algumas imagens `Demented` pareciam destacar regiões centrais, enquanto mapas de imagens `NonDemented` mostravam ativações no fundo escuro. Isso levantou a hipótese de *shortcut learning*. São observações qualitativas de uma execução antiga, não prova de causalidade nem de foco exclusivo no cérebro.

### 3. Recorte do fundo

Foi testado um recorte por limiar de intensidade para reduzir o fundo preto. Os resultados registrados foram:

| Métrica | Valor registrado |
| :--- | ---: |
| Acurácia | 79,60% |
| Recall (`Demented`) | 70,25% |
| AUC | 0,8835 |

O recorte reduzia parte do fundo, mas as visualizações Grad-CAM ainda mostravam ativações próximas às bordas. O limiar de intensidade não segmenta anatomicamente o cérebro.

### 4. Auditoria de orientação e aumento de dados

Uma auditoria exploratória comparou a proporção largura/altura das imagens recortadas. As anotações registradas foram:

| Classe | Proporção média (L/A) | Horizontais | Verticais |
| :--- | ---: | ---: | ---: |
| `NonDemented` | 1,41 | 173 | 27 |
| `Demented` | 1,23 | 133 | 47 |

Há uma inconsistência no registro original: o texto descreve 200 imagens por classe, mas as contagens exibidas somam 180 para `Demented`. Portanto, esses números devem ser tratados como uma auditoria exploratória, não como uma medição confirmada.

Em seguida foram testados padding quadrado e aumentos de dados, incluindo rotações e flips. O resultado registrado para esse experimento foi AUC `0,8347`. As imagens Grad-CAM pareceram menos concentradas no fundo em alguns exemplos, mas isso não demonstra que o modelo aprendeu apenas características do tecido cerebral.

### 5. Confundidores demográficos e migração para execução local

A revisão dos metadados encontrou pacientes sem CDR preenchido que eram muito mais jovens. Os registros históricos indicavam idade mediana de 23 anos para `CDR = NaN`, em comparação com medianas maiores para os grupos com CDR preenchido. Uma auditoria anterior também registrou AUC de idade de aproximadamente `0,83` na base sem o filtro atual.

Isso mostrou que parte do desempenho poderia refletir idade, e não somente sinais das imagens. A base foi então filtrada para `Age >= 60` e `CDR` preenchido.

Na migração do Colab para execução local também foi necessário adaptar o uso dos caminhos: a base atual tem a coluna `path`, enquanto o notebook anterior esperava `colab_path`. O notebook local deriva o caminho da imagem a partir de `path`.

### 6. Pipeline 60+ anterior — execução em CPU

Uma execução anterior do pipeline filtrado 60+ foi registrada com melhor época 1/5. Os resultados anotados foram:

| Métrica | Valor histórico |
| :--- | ---: |
| Acurácia por paciente | 46,51% |
| Recall por paciente | 100,00% |
| F1 por paciente | 63,49% |
| AUC por paciente | 0,8326 |
| AUC por imagem | 0,6601 |

Essa versão também tinha resultados demográficos e configuração diferentes. Ela é mantida aqui como parte do histórico, mas não representa a versão revisada atual.

**Nota sobre máscaras:** registros anteriores mencionaram uma “máscara cerebral” por limiar de intensidade. Não havia máscaras anatômicas disponíveis. Um limiar de brilho ou um recorte aproximado não é uma máscara cerebral e não comprova que o modelo esteja olhando somente para o cérebro.

### 7. Pipeline 60+ revisado — execução atual

A base `dataset_filtrado_60mais.csv` contém 57.815 imagens:

| Split | Imagens | `NonDemented` (0) | `Demented` (1) |
| :--- | ---: | ---: | ---: |
| Treino | 38.536 | 12.368 | 26.168 |
| Validação | 6.112 | 2.800 | 3.312 |
| Teste | 13.167 | 4.577 | 8.590 |

A separação é agrupada por `patient_id`: 131 pacientes de treino, 24 de validação e 43 de teste, sem sobreposição. A validação é criada com `GroupShuffleSplit(test_size=0.15)` e não é estratificada por `target`.

O notebook usa MobileNetV2 pré-treinado, ajusta os dois últimos blocos e o classificador, aplica `BCEWithLogitsLoss` com ponderação de classe e usa Adam. O treino tem até 8 épocas e *early stopping* com paciência 3. O melhor checkpoint é escolhido exclusivamente pela **AUC de validação agregada por paciente**.

#### Resultado da validação

- **Melhor checkpoint:** época 1/8.
- **AUC de validação por paciente:** `0,8357`.
- **Early stopping:** encerrou o treino na época 4.
- **Acurácia por paciente na validação:** `75,00%`.
- **Recall por paciente na validação:** `50,00%`.

#### Resultado do teste

As probabilidades das fatias de cada paciente foram agregadas pela média; o limiar de decisão foi `0.5`.

| Métrica por paciente | Valor |
| :--- | ---: |
| Acurácia | 83,72% |
| Acurácia balanceada | 84,13% |
| Precisão | 78,26% |
| Recall (`Demented`) | 90,00% |
| F1-score | 83,72% |
| AUC | 0,9543 |

| Métrica por imagem | Valor |
| :--- | ---: |
| Acurácia | 70,46% |
| Acurácia balanceada | 71,82% |
| Precisão | 84,20% |
| Recall (`Demented`) | 67,37% |
| F1-score | 74,85% |
| AUC | 0,8172 |
| Loss | 0,3344 |

O teste por imagem tem 8.590 imagens `Demented` de 13.167; prever sempre `Demented` corresponderia a aproximadamente 65,24% de acurácia por imagem. A acurácia deve, portanto, ser interpretada junto com AUC, recall e métricas por paciente.

### 8. Auditorias do teste atual

No teste com 43 pacientes:

- **AUC somente da idade**, usando a direção direta: `0,4989`.
- **AUC do preditor binário de sexo** (`M=1`, `F=0`): `0,5478`.
- **AUC do modelo no subgrupo F:** `0,9792` (28 pacientes).
- **AUC do modelo no subgrupo M:** `0,9286` (15 pacientes).

Os subgrupos são pequenos; esses resultados são exploratórios e não demonstram generalização para outros pacientes ou conjuntos.

A auditoria Grad-CAM mediu `62,31%` de sobreposição média entre os pixels do top-20% do mapa e pixels da imagem acima do limiar de intensidade 15. Essa é uma heurística de brilho, **não uma medida de ativação dentro do cérebro**: não existem máscaras anatômicas no projeto.

## ✦ Histórico resumido

Os valores antigos abaixo são registros de experimentos anteriores e não devem ser comparados diretamente com a avaliação atual:

| Experimento | Configuração registrada | Acurácia | Recall (`Demented`) | AUC |
| :--- | :--- | :---: | :---: | :---: |
| **01. Baseline** | Sem tratamento de bordas | 82,20% | 81,00% | 0,8876 |
| **02. Crop** | Recorte automático | 79,60% | 70,25% | 0,8835 |
| **03. Padding + rotação** | Recorte, padding e aumento de dados | 74,70% | 63,50% | 0,8347 |
| **04. Fine-tuning histórico** | Data augmentation e fine-tuning | 82,50% | 83,50% | 0,9096 |
| **04 (v2). Pipeline 60+ revisado** | Teste por paciente | **83,72%** | **90,00%** | **0,9543** |

Os resultados atuais por imagem e por paciente são apresentados separadamente acima porque medem unidades diferentes.

## ✦ Grad-CAM e interpretação

O Grad-CAM é usado como ferramenta exploratória para visualizar regiões associadas à previsão. Ele não demonstra causalidade e não valida foco cerebral exclusivo. O recorte do notebook atual usa limiar de intensidade `15` e *padding* quadrado; não aplica máscara anatômica.

Imagens Grad-CAM de experimentos anteriores podem ser mantidas como evidência histórica, desde que suas legendas não afirmem que o modelo “olha dentro do cérebro”. A avaliação numérica atual é apenas a sobreposição do mapa com pixels não escuros.

## ✦ Artefatos gerados

Na execução atual:

- O melhor checkpoint foi salvo em `modelo_60mais.pth`.
- As métricas por imagem, por paciente e as auditorias foram salvas em `mobilenetv2_patient_test_metrics.json`.
- A figura Grad-CAM é salva como `gradcam_test_examples.png` no diretório de trabalho do notebook.

## ✦ Como executar

1. **Clone o repositório:**

```bash
git clone https://github.com/Madoard/oasis-alzheimer-mri-classifier.git
```

2. **Instale as dependências:**

```bash
pip install -r requirements.txt
```

3. **Configure os dados:** coloque `dataset_filtrado_60mais.csv` e as pastas de imagens no local esperado pelo notebook. A célula de configuração usa um caminho absoluto do Windows; ajuste `ARCHIVE_DIR` para a pasta correta no seu computador.

4. **Execute o notebook:** abra `0-alzheimer_mri_mobilenetv2.ipynb` no Jupyter ou VS Code e execute as células em ordem. Executar novamente inicia um novo treino e atualiza os artefatos.

## ✦ Interface Streamlit

O `streamlit_app.py` não faz inferência do modelo nesta versão: o upload exibe a imagem, mas não gera previsão nem Grad-CAM. A interface não foi alterada nesta revisão e não deve ser descrita como uma aplicação de classificação em tempo real.

## ✦ Limitações

- A avaliação atual usa uma única divisão de teste com 43 pacientes.
- Os resultados de AUC por sexo vêm de grupos pequenos e precisam de validação adicional.
- O recorte por intensidade não é uma máscara anatômica e pode manter regiões que não pertencem ao cérebro.
- Grad-CAM é exploratório e não valida foco cerebral exclusivo.
- Resultados históricos usam experimentos e divisões anteriores e não são diretamente comparáveis ao pipeline 60+ atual.
- O desempenho em uma única divisão não demonstra generalização para outros conjuntos de dados.
- O projeto é exclusivamente educacional e não substitui avaliação clínica.

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
