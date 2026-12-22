<div align="center">

  <p>─────────────────────── ✦ ───────────────────────</p>

  <h1>꒰ა OASIS Alzheimer MRI Classifier ໒꒱</h1>

  <p>
    <i>Classificador binário de ressonância magnética cerebral em PyTorch (MobileNetV2) com auditoria qualitativa via Grad-CAM e separação por paciente.</i>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-FFB7C5?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-E6E6FA?style=for-the-badge&logo=pytorch&logoColor=555555" alt="PyTorch" />
    <img src="https://img.shields.io/badge/MobileNetV2-FFD1DC?style=for-the-badge&logo=pytorch&logoColor=white" alt="MobileNetV2" />
    <img src="https://img.shields.io/badge/Grad--CAM-E6E6FA?style=for-the-badge&logo=googlecolab&logoColor=555555" alt="Grad-CAM" />
  </p>

  <p>
    <sub><i>⚠ <b>Aviso Ético:</b> Projeto estritamente educacional e de portfólio. O modelo não possui validação clínica e não substitui diagnóstico médico.</i></sub>
  </p>
</div>

<br/>

### ✦ Resumo

Pipeline de Visão Computacional e *Transfer Learning* com **MobileNetV2** para classificação binária de imagens de ressonância magnética (`NonDemented` vs. `Demented`) do dataset **OASIS MRI**. O foco principal foi **auditar o comportamento do modelo** para evitar armadilhas comuns em imagens médicas, como *data leakage* (vazamento de dados) e atalhos visuais (*shortcuts*).

### ✦ Metodologia e Dados

- **Dataset:** OASIS MRI (`dataset_colab.csv`).
- **Separação por paciente:** Divisão realizada estritamente **por paciente** para impedir que fatias cerebrais do mesmo indivíduo apareçam simultaneamente no treino e no teste.
  - *Pacientes no treino:* `[inserir número]`
  - *Pacientes no teste:* `[inserir número]`
- **Referência (baseline trivial):** Como o conjunto de teste possui 600 imagens `NonDemented` em 1.000, um modelo que previsse sempre `NonDemented` já atingiria **60,0%** de acurácia — referência utilizada para contextualizar os ganhos reais do classificador.
- **Explicabilidade (Grad-CAM):** Mapas de calor gerados a cada experimento para inspecionar quais regiões da imagem influenciaram a decisão da rede.

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Diário de Bordo e Experimentos

| Experimento | Descrição | Acurácia | Recall (`Demented`) | AUC | Principais Achados |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **01. Baseline** | Treino inicial sem tratamento de bordas | 82,20% | 81,00% | 0,8876 | Grad-CAM revelou atalho no fundo preto/bordas da imagem. |
| **02. Crop** | Recorte automático para reduzir fundo preto | 79,60% | 70,25% | 0,8835 | Reduziu ruído periférico, mas revelou assimetria nas fatias. |
| **03. Padding + Rotação** | Recorte com padding, rotação e auditoria de orientação | 74,70% | 63,50% | 0,8347 | Identificado viés de orientação: mais fatias verticais/rotacionadas em `Demented`. |
| **04. Fine-tuning** | Data Augmentation + Fine-tuning leve (8 épocas) | **82,50%** | **83,50%** | **0,9096** | Ativações centralizadas em `Demented` e resíduo de borda em `NonDemented`. |

<p align="center"><i>Métricas agregadas elevadas não substituem auditoria qualitativa — especialmente em aplicações na área da saúde.</i></p>

### ✦ Evidências Visuais

<div align="center">
  <img src="03/01-vies-orientacao.png.png" alt="Comparação de orientação entre NonDemented e Demented" width="85%" />
  <p><i>Assimetria de orientação identificada entre classes: maior proporção de fatias verticais/rotacionadas em <b>Demented</b>.</i></p>
  <br/>
  <img src="05/01-gradcam-finetuning.png.png" alt="Grad-CAM NonDemented (0.01)" width="48%" />
  <img src="05/02-gradcam-finetuning.png.png" alt="Grad-CAM NonDemented (0.00)" width="48%" />
  <br/>
  <img src="05/03-gradcam-finetuning.png.png" alt="Grad-CAM Demented (0.92)" width="48%" />
  <img src="05/04-gradcam-finetuning.png.png" alt="Grad-CAM Demented (0.93)" width="48%" />
  <p><i>Experimento 4 (<b>0.9096 AUC</b>): ativações centralizadas em <b>Demented</b> (0.92 e 0.93) e resíduo de borda em <b>NonDemented</b> (0.00 e 0.01).</i></p>
</div>

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Como Executar

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/Madoard/oasis-alzheimer-mri-classifier.git](https://github.com/Madoard/oasis-alzheimer-mri-classifier.git)
   cd oasis-alzheimer-mri-classifier
   ```
2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Execute o notebook:**
   Abra o arquivo `alzheimer_mri_mobilenetv2.ipynb` no **Google Colab** (recomendado com GPU/CUDA) ou Jupyter Notebook para reproduzir o treinamento e os mapas Grad-CAM.

### ✦ Limitações e Próximos Passos

- **Validação separada do teste:** Os checkpoints foram monitorados pelo AUC do conjunto de teste; no Experimento 4, o melhor resultado ocorreu na última época (8ª), mantendo o resultado final inalterado. Como evolução (v2), o ideal é fixar o número de épocas ou separar um conjunto de **validação** por paciente para seleção de hiperparâmetros.
- **Reprodutibilidade do split:** Incluir no repositório o script responsável por gerar o `dataset_colab.csv` com a checagem explícita de zero pacientes em comum entre treino e teste.
- **Grad-CAM quantitativo:** Medir numericamente a fração do mapa de ativação que cai fora da região cerebral em todo o conjunto de teste.
- **Interface interativa:** Disponibilizar uma aplicação simples em **Streamlit** para upload de imagens e visualização do Grad-CAM em tempo real.

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
