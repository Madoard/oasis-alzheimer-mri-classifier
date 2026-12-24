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

Na base atual, `target=1` reúne as categorias `MildDemented`, `ModerateDemented` e `VeryMildDemented`; `target=0` corresponde a `NonDemented`. A classificação é experimental e não representa uma avaliação clínica.

### ✦ Dados e divisão

- **Base:** `dataset_filtrado_60mais.csv`, filtrada para pacientes com `Age >= 60` e `CDR` preenchido.
- **Total:** 57.815 imagens — 19.745 `NonDemented` (`target=0`) e 38.070 `Demented` (`target=1`).
- **Divisão por imagem:**

| Split | Imagens | `NonDemented` (0) | `Demented` (1) |
| :--- | ---: | ---: | ---: |
| Treino | 38.536 | 12.368 | 26.168 |
| Validação | 6.112 | 2.800 | 3.312 |
| Teste | 13.167 | 4.577 | 8.590 |

- **Separação por paciente:** treino, validação e teste são separados por `patient_id`; na divisão verificada, há 131 pacientes de treino, 24 de validação e 43 de teste, sem sobreposição.
- **Validação:** criada a partir do split de treino usando `GroupShuffleSplit(test_size=0.15)`. A divisão é agrupada por paciente, mas não estratificada por `target`.
- `target=1` reúne `MildDemented`, `ModerateDemented` e `VeryMildDemented`; `target=0` corresponde a `NonDemented`.

O baseline trivial de **60%** citado em experimentos antigos referia-se a outro conjunto de teste, com 1.000 imagens e outra distribuição de classes. Ele não deve ser aplicado automaticamente à base 60+ atual.

### ✦ Pipeline atual do notebook

- **Modelo:** MobileNetV2 com pesos pré-treinados; os dois últimos blocos convolucionais e o classificador são ajustados.
- **Treinamento:** `BCEWithLogitsLoss` com ponderação de classe, Adam, até 8 épocas e *early stopping* com paciência 3.
- **Seleção do checkpoint:** AUC de validação agregada por paciente. As probabilidades das fatias de cada paciente são combinadas pela média.
- **Pré-processamento:** recorte aproximado do fundo usando limiar de intensidade `15` e *padding* quadrado. Isso **não é segmentação nem máscara cerebral**.
- **Aumento de dados:** rotação de até `10°` e pequenas translações e alterações de escala. O pipeline atual não usa flips.
- **Avaliação:** o notebook calcula métricas no teste por imagem e por paciente; a avaliação por paciente usa a média das probabilidades das fatias e limiar `0.5`.

### ✦ Histórico dos experimentos

Os valores abaixo são os que estavam registrados para experimentos anteriores. Eles não foram revalidados com a base 60+ atual e **não devem ser apresentados como resultados do pipeline atual**.

| Experimento histórico | Configuração registrada | Acurácia | Recall (`Demented`) | AUC | Observação |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **01. Baseline** | Sem tratamento de bordas | 82,20% | 81,00% | 0,8876 | Grad-CAM foi usado para inspeção qualitativa. |
| **02. Crop** | Recorte automático | 79,60% | 70,25% | 0,8835 | Experimento anterior à base filtrada 60+. |
| **03. Padding + rotação** | Recorte, padding e aumento de dados | 74,70% | 63,50% | 0,8347 | Experimento anterior à base filtrada 60+. |
| **04. Fine-tuning** | Data augmentation e fine-tuning | 82,50% | 83,50% | 0,9096 | Resultado histórico; divisão e conjunto não devem ser confundidos com a avaliação atual. |
| **04 (v2). Pipeline 60+ revisado** | MobileNetV2; 38.536 imagens de treino, 6.112 de validação e 13.167 de teste; avaliação por paciente (43 pacientes, média das probabilidades das fatias, limiar 0,5) | **83,72%** | **90,00%** | **0,9543** *(teste por paciente)* | Melhor checkpoint: época 1/8; AUC de validação por paciente: 0,8357. Por imagem: acurácia 70,46%, recall 67,37%, AUC 0,8172. |

Na execução local anterior à revisão mais recente, foi registrada AUC de validação **0,7714 por imagem**, na época 3. Essa métrica não é AUC por paciente e não representa um resultado da versão atual, que passou a selecionar o checkpoint pela validação agregada por paciente.

### ✦ Grad-CAM e auditorias

O Grad-CAM é usado como ferramenta **exploratória e qualitativa** para visualizar regiões associadas à previsão. Ele não demonstra causalidade nem prova que o modelo analisa exclusivamente o cérebro.

A auditoria numérica atual compara os pixels de maior intensidade do mapa com pixels da imagem acima de um limiar de brilho. É apenas uma **heurística de intensidade**: sem máscaras anatômicas, não se deve descrever essa medida como “ativação dentro do cérebro”.

Em uma execução anterior foram registrados AUC de idade direta `0,4989` e AUC do preditor binário de sexo (`M=1`, `F=0`) `0,5478`. São resultados exploratórios do teste daquela execução; devem ser reproduzidos após executar novamente o pipeline. A comparação entre a AUC de validação do modelo e uma AUC demográfica calculada no teste não basta, por si só, para concluir que o modelo aprendeu sinal visual além dos confundidores.

### ✦ Artefatos gerados

Ao executar novamente o notebook:

- O melhor `state_dict` será salvo em `modelo_60mais.pth`.
- As métricas por imagem, por paciente e as auditorias demográficas serão salvas em `mobilenetv2_patient_test_metrics.json`.
- Os outputs antigos das células alteradas foram limpos; os novos arquivos e resultados só aparecerão após executar as células novamente.

O arquivo `modelo_60mais.pth` que já existia antes dessa revisão é anterior ao código atualizado e não deve ser tratado como o novo checkpoint.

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

4. **Execute o notebook:** abra `0-alzheimer_mri_mobilenetv2.ipynb` no Jupyter ou VS Code e execute as células em ordem. Para gerar o novo checkpoint e o JSON, é necessário executar novamente o treino e a auditoria.

### ✦ Interface Streamlit

O `streamlit_app.py` não faz inferência do modelo nesta versão: o upload exibe a imagem, mas não gera previsão nem Grad-CAM. A interface também não foi alterada nesta revisão. Portanto, não deve ser descrita como uma aplicação de classificação em tempo real.

### ✦ Limitações

- A base de teste contém 43 pacientes; resultados por subgrupo devem ser interpretados com cautela.
- O recorte por intensidade não é uma máscara anatômica e pode manter regiões que não pertencem ao cérebro.
- Grad-CAM é exploratório e não valida foco cerebral exclusivo.
- Os resultados históricos usam experimentos e divisões anteriores e não são diretamente comparáveis ao pipeline 60+.
- O projeto é exclusivamente educacional e não substitui avaliação clínica.

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
