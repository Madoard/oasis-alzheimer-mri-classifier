# 🧠 Classificador de Alzheimer em Ressonância Magnética (OASIS MRI)

Projeto de Visão Computacional e Aprendizado Profundo desenvolvido com **PyTorch** e **MobileNetV2** para classificação binária de imagens de ressonância magnética cerebral (`NonDemented` vs. `Demented`) a partir do dataset **OASIS MRI**.

> **Aviso Ético:** Este é um projeto estritamente educacional e de portfólio, desenvolvido para estudo de Visão Computacional e boas práticas em Ciência de Dados. O modelo **não** possui validação clínica e **não** deve ser utilizado para diagnóstico ou tomada de decisão médica.

---

### ✦ Visão Geral e Metodologia

O foco principal deste projeto não foi apenas buscar uma acurácia alta, mas **auditar o comportamento do modelo** para evitar armadilhas comuns em imagens médicas, como *data leakage* (vazamento de dados) e atalhos visuais (*shortcuts*).

* **Dataset:** OASIS MRI (`dataset_colab.csv`).
* **Separação dos dados:** Divisão realizada **por paciente** (evitando que fatias do mesmo paciente apareçam no treino e no teste simultaneamente).
  * *Pacientes no treino:* `[inserir número]`
  * *Pacientes no teste:* `[inserir número]`
* **Referência (baseline trivial):** Como o conjunto de teste possui 600 imagens `NonDemented` em 1.000, um modelo que previsse sempre `NonDemented` já atingiria **60,0%** de acurácia — referência utilizada para contextualizar os ganhos reais do modelo.
* **Modelo base:** `MobileNetV2` (Transfer Learning com PyTorch).
* **Explicabilidade:** Mapas de calor **Grad-CAM** gerados em cada etapa para inspecionar quais regiões da imagem influenciaram a decisão do modelo.

---

### ✦ Diário de Bordo e Experimentos

| Experimento | Descrição | Acurácia | Recall (`Demented`) | AUC | Principais Achados |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **01. Baseline** | Treino inicial sem tratamento de bordas | ~82,1% | — | — | Grad-CAM revelou atalho no fundo preto/bordas da imagem. |
| **02. Crop** | Recorte automático para reduzir fundo preto | — | — | — | Reduziu ruído periférico, mas revelou assimetria nas fatias. |
| **03. Orientação** | Auditoria de orientação e proporção do dataset | — | — | — | Identificado viés de orientação: mais fatias verticais/rotacionadas em `Demented`. |
| **04. Fine-tuning** | Data Augmentation + Fine-tuning leve (8 épocas) | **82,50%** | **83,50%** | **0,9096** | Ativações centralizadas em `Demented` e resíduo de borda residual em `NonDemented`. |

*(Métricas agregadas elevadas não substituem auditoria qualitativa — especialmente em aplicações na área da saúde.)*

---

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

---

### ✦ Como Executar

1. Faça o clone do repositório:
```bash
git clone https://github.com/Madoard/oasis-alzheimer-mri-classifier.git
cd oasis-alzheimer-mri-classifier
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

3. Abra o notebook `oasis_alzheimer_mri_classifier.ipynb` no **Google Colab** (recomendado com GPU/CUDA) ou Jupyter Notebook para reproduzir o treinamento e a geração dos mapas Grad-CAM.

---

### ✦ Limitações e Próximos Passos

* **Limitação metodológica:** A comparação entre os experimentos foi realizada sobre o mesmo conjunto de teste (ainda que separado por paciente). Como evolução (v2), o ideal é separar um conjunto de **validação** por paciente para escolha de hiperparâmetros/experimentos e manter o teste exclusivamente para avaliação final.
* **Grad-CAM quantitativo:** Medir numericamente a fração do mapa de ativação que cai fora da região cerebral em todo o conjunto de teste.
* **Interface interativa:** Disponibilizar uma aplicação simples em **Streamlit** para upload de imagens e visualização do Grad-CAM em tempo real.
