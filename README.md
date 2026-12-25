<div align="center">

  <p>─────────────────────── ✦ ───────────────────────</p>

  <h1>꒰ა OASIS Alzheimer MRI Classifier ໒꒱</h1>

  <p>
    <i>Classificação experimental de MRI com MobileNetV2, PyTorch e avaliação separada por paciente.</i>
  </p>
  
  <p>
    <img src="https://img.shields.io/badge/Python-FFB7C5?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/PyTorch-E6E6FA?style=for-the-badge&logo=pytorch&logoColor=555555" alt="PyTorch" />
    <img src="https://img.shields.io/badge/MobileNetV2-FFD1DC?style=for-the-badge&logo=pytorch&logoColor=white" alt="MobileNetV2" />
    <img src="https://img.shields.io/badge/Grad--CAM-E6E6FA?style=for-the-badge&logo=googlecolab&logoColor=555555" alt="Grad-CAM" />
  </p>

  <p>
    <sub><i>⚠ <b>Aviso:</b> Projeto educacional e de portfólio. Não possui validação clínica e não deve ser usado para triagem ou diagnóstico médico.</i></sub>
  </p>
</div>

<br/>

## ✦ Interface Streamlit

O dashboard interativo com o histórico dos experimentos, métricas por paciente e por imagem, auditorias de confundidores e visualização do Grad-CAM está disponível online:

<p align="center">
  <a href="https://oasis-alzheimer-mri-classifier-fdmwbe8xlgjrgduaosfpld.streamlit.app/" target="_blank">
    <img src="https://img.shields.io/badge/Streamlit_App-FFB7C5?style=for-the-badge&logo=streamlit&logoColor=white" alt="Abrir no Streamlit" />
  </a>
</p>

> O app apresenta a documentação e os resultados consolidados do pipeline; ele não realiza inferência em tempo real a partir de novos uploads.

## ✦ Sobre o projeto

Este projeto explora a classificação de fatias de ressonância magnética do dataset OASIS em duas classes: `NonDemented` e `Demented`. O modelo usa **MobileNetV2** com *transfer learning* em PyTorch.

O desenvolvimento passou por experimentos com recorte, *padding*, aumento de dados e inspeção Grad-CAM. A análise dos metadados também levou à criação de uma base filtrada para pacientes com 60 anos ou mais e CDR preenchido. O foco atual é reduzir vazamentos entre pacientes e avaliar o modelo em uma unidade mais significativa do que fatias isoladas: o paciente.

A documentação detalhada dos experimentos e das auditorias será organizada na aplicação Streamlit. Este README apresenta o projeto e os resultados principais.

## ✦ Dados e avaliação

- **Base atual:** `dataset_filtrado_60mais.csv`
- **Filtro:** `Age >= 60` e `CDR` preenchido
- **Classes:** `target=0` corresponde a `NonDemented`; `target=1` reúne `MildDemented`, `ModerateDemented` e `VeryMildDemented`.
- **Total:** 57.815 imagens
- **Separação:** agrupada por `patient_id`, sem pacientes compartilhados entre treino, validação e teste.

| Split | Imagens | Pacientes |
| :--- | ---: | ---: |
| Treino | 38.536 | 131 |
| Validação | 6.112 | 24 |
| Teste | 13.167 | 43 |

As métricas por paciente são calculadas pela média das probabilidades das fatias daquele paciente, usando limiar de decisão `0.5`. O melhor checkpoint é selecionado pela AUC de validação por paciente.

## ✦ Resultados principais

O checkpoint atual foi selecionado na **época 1**, com AUC de validação por paciente de **0,8357**. O *early stopping* encerrou o treinamento na época 4.

| Nível de avaliação | Amostra | Acurácia | Recall (`Demented`) | AUC |
| :--- | ---: | ---: | ---: | ---: |
| **Por paciente** | 43 pacientes | **83,72%** | **90,00%** | **0,9543** |
| Por imagem | 13.167 imagens | 70,46% | 67,37% | 0,8172 |

A avaliação por imagem e por paciente mede unidades diferentes; os resultados devem ser lidos separadamente. A avaliação foi feita em uma única divisão de teste e ainda precisa de validação externa.

## ✦ Auditoria e interpretabilidade

O projeto inclui auditorias exploratórias de idade, sexo e Grad-CAM. No teste atual, a AUC somente da idade foi `0,4989`, e a AUC do preditor binário de sexo (`M=1`, `F=0`) foi `0,5478`.

O Grad-CAM ajuda a visualizar regiões associadas às previsões, mas não demonstra causalidade nem confirma que o modelo analisa exclusivamente o cérebro. Não há máscaras anatômicas disponíveis; o recorte por intensidade usado no pré-processamento não é uma segmentação cerebral.

<div align="center">
  <img src="03/01-vies-orientacao.png.png" alt="Auditoria de orientação das imagens" width="85%" />
  <p><i>Auditoria exploratória da orientação das imagens.</i></p>

  <br/>

  <img src="01/01-gradcam-baseline.png.png" alt="Grad-CAM baseline — exemplo 1" width="48%" />
  <img src="01/02-gradcam-baseline.png.png" alt="Grad-CAM baseline — exemplo 2" width="48%" />
  <br/>
  <img src="01/03-gradcam-baseline.png.png" alt="Grad-CAM baseline — exemplo 3" width="48%" />
  <img src="01/04-gradcam-baseline.png.png" alt="Grad-CAM baseline — exemplo 4" width="48%" />
  <p><i>Exemplos qualitativos do Grad-CAM baseline; não comprovam foco exclusivo no cérebro.</i></p>
</div>

## ✦ Como executar

1. **Clone o repositório:**

```bash
git clone https://github.com/Madoard/oasis-alzheimer-mri-classifier.git
```

2. **Instale as dependências:**

```bash
pip install -r requirements.txt
```

3. **Prepare os dados:** baixe as imagens do OASIS, coloque as pastas na raiz do projeto e execute:

```bash
python mapear_imagens.py
python preparar_dataset_60mais.py
```

No notebook, ajuste `ARCHIVE_DIR` para a pasta onde está o `dataset_filtrado_60mais.csv`.

4. **Execute o notebook:** abra `0-alzheimer_mri_mobilenetv2.ipynb` no Jupyter ou VS Code e execute as células em ordem. O treino salva `modelo_60mais.pth`; a auditoria salva `mobilenetv2_patient_test_metrics.json`.

## ✦ Limitações

- Projeto experimental, sem validação clínica ou externa.
- O teste atual contém 43 pacientes; resultados por subgrupo têm amostras pequenas.
- Recorte por intensidade não é máscara anatômica.
- O projeto não substitui avaliação ou diagnóstico médico.

## Limitação observada no Grad-CAM

Nos exemplos do modelo atual, parte da atenção cai no fundo, fora do cérebro. O modelo pode estar usando atalhos, e isso ainda precisa ser investigado.

![Grad-CAM do modelo atual](gradcam_test_examples.png)

<br/>

<div align="center">
  <p>°•. ✦ .•° ────── ꒰ ✦ ꒱ ────── °•. ✦ .•°</p>
  <p><i>Feito por <b>Eduarda Gonçalves</b></i></p>
</div>
