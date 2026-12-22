<div align="center">

  <p>─────────────────────── ✦ ───────────────────────</p>

  <h1>꒰ა OASIS Alzheimer's MRI Classifier ໒꒱</h1>

  <p>
    <i>Projeto de estudo em Visão Computacional com PyTorch e MobileNetV2 para classificação binária de ressonâncias magnéticas (MRI), focado em auditoria visual e detecção de vieses com Grad-CAM.</i>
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

Classifica fatias 2D de ressonância magnética cerebral (dataset **OASIS**) entre **`NonDemented`** e **`Demented`**. Mais do que buscar uma acurácia alta logo no primeiro teste, o objetivo principal foi **questionar os resultados**: usei mapas de calor (**Grad-CAM**) para checar onde a IA estava realmente olhando — e acabei descobrindo que, no começo, ela estava "colando" no fundo preto e na posição da cabeça!

> *Nota de transparência:* Este é um projeto de estudo feito por uma estudante. Usei documentação técnica e ferramentas de IA para acelerar a escrita do código em PyTorch, enquanto foquei em entender a lógica, testar hipóteses, analisar as métricas e auditar visualmente os resultados.

### ✦ Tecnologias

- **Python 3.x:** Linguagem principal para organizar o pipeline, os scripts de pré-processamento e os testes.
- **PyTorch & Torchvision:** Estruturação do `Dataset`, `DataLoader`, *Transfer Learning* e *fine-tuning* com **MobileNetV2**.
- **NumPy & Pillow (PIL):** Manipulação das matrizes de imagem, recorte do fundo preto e *padding* quadrado sem distorcer o cérebro.
- **Pandas & Scikit-learn:** Leitura do `dataset_colab.csv` e cálculo das métricas (`Accuracy`, `Recall`, `F1-Score` e `ROC-AUC`).
- **Matplotlib:** Visualização dos resultados e geração dos mapas de calor **Grad-CAM**.

### ✦ Como os Dados Foram Preparados

- **Prevenção de *Data Leakage*:** A divisão entre treino e teste foi feita **por paciente** (*patient-level split*), garantindo que fatias da mesma pessoa não aparecessem ao mesmo tempo nos dois lados.
- **Amostra dos experimentos:** 4.000 imagens para treino e 1.000 imagens para teste (`600 NonDemented` e `400 Demented`).
- **Tratamento de imagem (`crop_and_pad_brain`):** Recorte do excesso de fundo preto seguido de preenchimento quadrado para preservar a proporção original do cérebro, além de `RandomRotation(180)` no treino para quebrar vieses de orientação.

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Evolução dos Experimentos

| Experimento | O que mudou | Épocas | Acurácia | Recall | F1-Score | AUC | O que o Grad-CAM mostrou |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline** | Imagens cruas (base congelada) | 3 | 82.10% | 83.75% | ~79.00% | 0.8883 | Nas fotos `NonDemented`, olhava para o fundo preto. |
| **2. Crop simples** | Cortei o fundo preto e estiquei p/ 224x224 | 3 | 77.70% | 61.50% | — | 0.8813 | Começou a decorar (*overfitting*) e vazava p/ borda. |
| **3. Pad + Rotação** | Corte sem distorcer + giro aleatório no treino | 3 | 74.90% | 53.75% | — | 0.8427 | Foco bem mais limpo **dentro do cérebro**, mas faltou treino. |
| **4. Fine-tuning** | Mesmo do 3 + últimos 2 blocos liberados | 8 | **82.50%** | **83.50%** | **79.24%** | **0.9096** | Acertou forte `Demented` (0.92–0.93) no miolo, mas ainda com resíduo na borda em `NonDemented`. |

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ O Que Eu Descobri na Auditoria

- **O atalho do fundo preto:** No Baseline, a acurácia já bateu **82.10%**, mas o Grad-CAM mostrou que, nas imagens `NonDemented`, a rede estava prestando mais atenção no **fundo preto** do que no tecido cerebral.
- **Viés de orientação (quase todas as `NonDemented` deitadas):** Analisando 200 amostras de cada classe, encontrei uma diferença clara de formato:
  - **`NonDemented`:** média L/A de `1.41` — 173 horizontais (`86.5%`) e 27 verticais (`13.5%`).
  - **`Demented`:** média L/A de `1.23` — 133 horizontais (`73.9%`) e 47 verticais (`26.1%`).
  - Na prática, a rede percebeu que *"foto deitada = provavelmente NonDemented"* e usou isso como atalho.
- **Limitação final (honestidade sobre o modelo):** Mesmo chegando a **0.9096 de AUC** no Experimento 4, o Grad-CAM ainda mostrou pontos de atenção na borda preta em algumas amostras `NonDemented` (`0.00` e `0.01`). Isso reforça que **nota alta no teste não garante confiabilidade clínica**.

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Evidências Visuais

*(Suba os 3 prints na pasta `assets/` do repositório com esses nomes)*

<div align="center">
  <img src="assets/vies-orientacao.png" alt="Comparação de orientação entre NonDemented e Demented" width="85%" />
  <p><i>Comparação entre classes: maior presença de fatias verticais/rotacionadas em <b>Demented</b>.</i></p>
  <br/>
  <img src="assets/gradcam-exp4.png" alt="Grad-CAM do Experimento 4" width="75%" />
  <p><i>Experimento 4 (<b>0.9096 AUC</b>): foco centralizado nas imagens <b>Demented</b> (0.92 e 0.93) e resíduo de borda em <b>NonDemented</b> (0.00 e 0.01).</i></p>
</div>

<p align="center">─────────────────────── · ───────────────────────</p>

### ✦ Como Executar

1. Prepare o dataset **OASIS** e gere o arquivo `dataset_colab.csv` com a coluna `split` (`train`/`test`) separada por paciente.
2. Abra o notebook no **Google Colab** (recomendado habilitar a GPU `T4`).
3. Execute as células em sequência para reproduzir os 4 experimentos e gerar os mapas de calor Grad-CAM.

### ✦ Próximos Passos (v2.0)

- [ ] Criar uma interface interativa em **Streamlit** (no estilo do *DataTalker SQL*) onde dê para subir uma fatia de MRI e ver a previsão + mapa de calor lado a lado *(uso estritamente educacional)*.
- [ ] Salvar e versionar os pesos do melhor modelo (`.pth`) para inferência direta no app.
- [ ] Alinhar espacialmente todas as fatias antes do treino para tentar zerar o ruído de borda na classe `NonDemented`.

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
