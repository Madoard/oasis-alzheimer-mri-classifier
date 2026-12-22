<div align="center">

  <p>─────────────────────── ✦ ───────────────────────</p>

  <h1>꒰ა OASIS Alzheimer's MRI Classifier ໒꒱</h1>

  <p>
    <i>Pipeline de Visão Computacional em PyTorch (MobileNetV2) para classificação binária de ressonâncias magnéticas (MRI), com foco em auditoria visual, prevenção de data leakage e mitigação de vieses via Grad-CAM.</i>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-FFB7C5?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-E6E6FA?style=for-the-badge&logo=pytorch&logoColor=555555" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Pandas-FFD1DC?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
    <img src="https://img.shields.io/badge/Google%20Colab-E6E6FA?style=for-the-badge&logo=googlecolab&logoColor=555555" alt="Google Colab" />
  </p>
</div>

<br/>

### ✦ Resumo

Classifica fatias 2D de ressonância magnética cerebral do dataset **OASIS** entre **`NonDemented`** e **`Demented`**. Mais do que maximizar métricas iniciais, o foco deste projeto foi **auditar o comportamento do modelo**: utilizando mapas de calor (**Grad-CAM**), identifiquei e tratei casos de *shortcut learning* relacionados ao fundo preto e à orientação estrutural das imagens.

> *Nota de transparência:* Projeto de estudo desenvolvido em ambiente acadêmico e de portfólio, com apoio de documentação técnica e ferramentas de IA para acelerar a implementação em PyTorch. O foco principal foi compreender a lógica do pipeline, formular hipóteses experimentais e validar criticamente os resultados.

### ✦ Tecnologias

- **Python 3.x:** Linguagem principal para orquestração do pipeline, pré-processamento e avaliação dos experimentos.
- **PyTorch & Torchvision:** Construção de `Dataset`/`DataLoader`, *Transfer Learning* e *fine-tuning* com **MobileNetV2**.
- **NumPy & Pillow (PIL):** Manipulação matricial das imagens, recorte de fundo preto e *padding* quadrado para preservação de proporção.
- **Pandas & Scikit-learn:** Leitura do `dataset_colab.csv` e cálculo de métricas (`Accuracy`, `Recall`, `F1-Score` e `ROC-AUC`).
- **Matplotlib:** Visualização comparativa das amostras e sobreposição dos mapas de calor **Grad-CAM**.

### ✦ Metodologia e Pré-processamento

- **Prevenção de *Data Leakage*:** Divisão entre treino e teste realizada **por paciente** (*patient-level split*), garantindo que fatias do mesmo indivíduo não coexistam nos dois conjuntos.
- **Amostra experimental:** 4.000 imagens de treino e 1.000 imagens de teste (`600 NonDemented` e `400 Demented`).
- **Normalização geométrica (`crop_and_pad_brain`):** Remoção do excesso de fundo preto seguida de *padding* quadrado para evitar distorção de aspecto, combinada com `RandomRotation(180)` e *flips* no treino para mitigar viés de orientação.

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Evolução dos Experimentos

| Experimento | Estratégia | Épocas | Acurácia | Recall | F1-Score | AUC | Diagnóstico (Grad-CAM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline** | Imagens brutas (base congelada) | 3 | 82.10% | 83.75% | ~79.00% | 0.8883 | *Shortcut learning* no fundo preto em `NonDemented`. |
| **2. Crop simples** | `crop_brain` (redimensionamento p/ 224x224) | 3 | 77.70% | 61.50% | — | 0.8813 | Sinais de *overfitting* e atenção residual nas bordas. |
| **3. Pad + Rotação** | `crop_and_pad_brain` + `RandomRotation(180)` | 3 | 74.90% | 53.75% | — | 0.8427 | Foco concentrado no tecido cerebral, porém modelo subtreinado. |
| **4. Fine-tuning leve** | `pad + rot` + últimos 2 blocos descongelados | 8 | **82.50%** | **83.50%** | **79.24%** | **0.9096** | Foco interno consistente em `Demented` (0.92–0.93); resíduo de borda em `NonDemented`. |

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Principais Achados da Auditoria

- ***Shortcut Learning* no fundo preto:** Embora o Baseline tenha alcançado **82.10% de acurácia** e **0.8883 de AUC**, o Grad-CAM revelou que as previsões `NonDemented` apoiavam-se majoritariamente nas regiões de fundo preto externas ao cérebro.
- **Viés estrutural de orientação:** A inspeção de 200 amostras por classe evidenciou uma assimetria clara na proporção largura/altura (L/A):
  - **`NonDemented`:** média L/A de `1.41` — 173 horizontais (`86.5%`) e 27 verticais (`13.5%`).
  - **`Demented`:** média L/A de `1.23` — 133 horizontais (`73.9%`) e 47 verticais (`26.1%`).
  - Essa diferença permitia ao modelo associar orientação horizontal à classe negativa como atalho estatístico.
- **Limitação remanescente:** Mesmo atingindo **0.9096 de AUC** no Experimento 4, algumas amostras `NonDemented` (`0.00` e `0.01`) ainda apresentaram ativações nas bordas pretas, reforçando que **métricas agregadas elevadas não substituem auditoria qualitativa em aplicações médicas**.

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Evidências Visuais

*(Suba os prints na pasta `assets/` do repositório com os nomes abaixo)*

<div align="center">
  <img src="assets/vies-orientacao.png" alt="Comparação de orientação entre NonDemented e Demented" width="85%" />
  <p><i>Assimetria de orientação identificada entre classes: maior proporção de fatias verticais/rotacionadas em <b>Demented</b>.</i></p>
  <br/>
  <img src="assets/gradcam-exp4.png" alt="Grad-CAM do Experimento 4" width="75%" />
  <p><i>Experimento 4 (<b>0.9096 AUC</b>): ativações centralizadas em <b>Demented</b> (0.92 e 0.93) e resíduo de borda em <b>NonDemented</b> (0.00 e 0.01).</i></p>
</div>

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Como Executar

1. Prepare o dataset **OASIS** e gere o arquivo `dataset_colab.csv` contendo a coluna `split` (`train`/`test`) particionada por paciente.
2. Abra o notebook no **Google Colab** (recomendado habilitar GPU `T4`).
3. Execute as células sequencialmente para reproduzir os 4 experimentos e gerar os mapas de calor Grad-CAM.

### ✦ Próximos Passos (v2.0)

- [ ] Desenvolver uma interface interativa em **Streamlit** (seguindo o padrão do *DataTalker SQL*) para upload de fatias MRI e visualização lado a lado da predição e do mapa Grad-CAM *(uso estritamente educacional)*.
- [ ] Exportar e versionar os pesos do melhor checkpoint (`.pth`) para inferência desacoplada do treinamento.
- [ ] Implementar alinhamento espacial das fatias no pré-processamento para eliminar definitivamente o ruído de borda na classe `NonDemented`.

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
