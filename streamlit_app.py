from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="OASIS Alzheimer MRI Classifier",
    layout="wide",
)

st.title("OASIS Alzheimer MRI Classifier")
st.write(
    "Classificador experimental de fatias de ressonância magnética com MobileNetV2 e PyTorch, "
    "separação por paciente e auditorias exploratórias com Grad-CAM."
)

st.warning(
    "Aviso ético: projeto educacional e de portfólio. O modelo não possui validação clínica "
    "e não deve ser usado para triagem ou diagnóstico médico."
)

# Paleta limpa para o tema escuro
COR_ACC = "#7EA6E0"
COR_RECALL = "#F4A261"
COR_AUC = "#E07A9A"
COR_NON_DEM = "#8ECAE6"
COR_DEM = "#E07A9A"
PLOTLY_CONFIG = {"displayModeBar": False}

GRADCAM_PATH = Path("gradcam_test_examples.png")

tab_resumo, tab_timeline, tab_metricas, tab_limitacoes = st.tabs(
    [
        "Resumo e Histórico",
        "Linha do Tempo",
        "Pipeline 60+ e Auditorias",
        "Limitações",
    ]
)

with tab_resumo:
    st.subheader("Objetivo")
    st.write(
        "Explorar a classificação binária de fatias de MRI do OASIS usando MobileNetV2, "
        "com atenção especial a vazamento de dados entre pacientes, confundidores demográficos "
        "e atalhos visuais."
    )
    st.write(
        "Na base atual, `target=0` corresponde a `NonDemented` e `target=1` reúne "
        "`MildDemented`, `ModerateDemented` e `VeryMildDemented`. "
        "A tarefa classifica imagens/fatias; não é diagnóstico clínico."
    )

    st.subheader("Evolução das métricas nos experimentos anteriores")
    st.write(
        "Os experimentos 01 a 04 abaixo foram **avaliados por imagem, em divisões anteriores**. "
        "O resultado atual do pipeline 60+ revisado (avaliado por paciente) está na aba "
        "**Pipeline 60+ e Auditorias** para não misturar unidades diferentes no mesmo gráfico."
    )

    df_hist_num = pd.DataFrame(
        {
            "Experimento": [
                "01. Baseline",
                "02. Crop",
                "03. Padding + rotação",
                "04. Fine-tuning histórico",
            ],
            "Acurácia (%)": [82.20, 79.60, 74.70, 82.50],
            "Recall Demented (%)": [81.00, 70.25, 63.50, 83.50],
            "AUC (%)": [88.76, 88.35, 83.47, 90.96],
        }
    )

    df_hist_melt = df_hist_num.melt(
        id_vars="Experimento",
        var_name="Métrica",
        value_name="Valor (%)",
    )

    fig_hist = px.bar(
        df_hist_melt,
        x="Experimento",
        y="Valor (%)",
        color="Métrica",
        barmode="group",
        text="Valor (%)",
        color_discrete_map={
            "Acurácia (%)": COR_ACC,
            "Recall Demented (%)": COR_RECALL,
            "AUC (%)": COR_AUC,
        },
        template="plotly_dark",
    )
    fig_hist.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_hist.update_layout(
        yaxis_range=[0, 108],
        legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=50, b=10),
        height=390,
    )
    st.plotly_chart(fig_hist, use_container_width=True, config=PLOTLY_CONFIG)

    st.subheader("Artefatos gerados")
    st.markdown(
        """
- Melhor checkpoint: `modelo_60mais.pth`
- Métricas e auditorias: `mobilenetv2_patient_test_metrics.json`
- Figura Grad-CAM: `gradcam_test_examples.png`
        """
    )

with tab_timeline:
    st.subheader("1. Baseline inicial no Colab")
    st.write(
        "Iniciado com `dataset_colab.csv` (4.000 imagens de treino e 1.000 de teste: "
        "600 `NonDemented` e 400 `Demented`). MobileNetV2 pré-treinado com base congelada, "
        "`BCEWithLogitsLoss`, Adam, batch size 32 e 3 épocas."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Acurácia", "82,20%")
    c2.metric("Recall (Demented)", "81,00%")
    c3.metric("AUC", "0,8876")
    st.info("Conclusão: as métricas iniciais foram promissoras, mas ainda não se sabia em que o modelo se baseava para decidir.")

    st.divider()

    st.subheader("2. Primeira auditoria Grad-CAM")
    st.write(
        "A primeira tentativa teve problema no cálculo de gradientes na rede congelada e foi ajustada "
        "para permitir gradientes durante a inferência."
    )
    st.info(
        "Conclusão: algumas imagens `Demented` destacavam regiões centrais, enquanto `NonDemented` "
        "mostravam ativações no fundo escuro, levantando a hipótese de shortcut learning."
    )

    st.divider()

    st.subheader("3. Recorte do fundo")
    st.write(
        "Testado recorte por limiar de intensidade para reduzir o fundo preto. "
        "Esse limiar não segmenta anatomicamente o cérebro."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Acurácia", "79,60%")
    c2.metric("Recall (Demented)", "70,25%")
    c3.metric("AUC", "0,8835")
    st.info("Conclusão: cortar parte do fundo derrubou o recall, mas não impediu o Grad-CAM de continuar ativando perto das bordas.")

    st.divider()

    st.subheader("4. Auditoria de orientação e aumento de dados")
    st.write(
        "Após o recorte, foi comparada a proporção largura/altura das imagens e testados "
        "padding quadrado, rotações e flips."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Proporção L/A (NonDemented)", "1,41")
    c2.metric("Proporção L/A (Demented)", "1,23")
    c3.metric("AUC após padding + rotação", "0,8347")
    st.info(
        "Conclusão: o padding e os aumentos reduziram a diferença de formato entre classes e "
        "a concentração no fundo em alguns exemplos, mas também baixaram a AUC."
    )

    st.divider()

    st.subheader("5. Confundidores demográficos")
    st.write(
        "A revisão dos metadados mostrou que pacientes sem `CDR` preenchido eram muito mais jovens "
        "(idade mediana de 23 anos). Uma auditoria anterior registrou AUC de idade de ~`0,83` na base sem filtro. "
        "Por isso, a base foi filtrada para `Age >= 60` e `CDR` preenchido."
    )
    st.info(
        "Conclusão: parte do desempenho inicial podia refletir idade em vez de sinais das imagens; "
        "o filtro 60+ reduziu esse confundidor."
    )

with tab_metricas:
    st.write(
        "**Conclusão:** no conjunto de teste com 43 pacientes, o modelo alcançou **AUC 0,9543** "
        "e **recall 90,00%** (agregado por paciente), com sinais fracos de viés por idade/sexo, "
        "mas a validação pequena (AUC 0,84, recall 50%) e a atenção no fundo no Grad-CAM mostram "
        "que o resultado ainda é experimental e não generalizável."
    )

    st.divider()

    st.subheader("Validação vs. Teste (por paciente)")
    st.write(
        "Melhor checkpoint selecionado na **época 1/8** pela AUC de validação por paciente "
        "(early stopping na época 4)."
    )

    col_val, col_test = st.columns(2)
    with col_val:
        st.markdown("**Validação (24 pacientes)**")
        v1, v2, v3 = st.columns(3)
        v1.metric("AUC", "0,8357")
        v2.metric("Acurácia", "75,00%")
        v3.metric("Recall", "50,00%")
    with col_test:
        st.markdown("**Teste (43 pacientes)**")
        t1, t2, t3 = st.columns(3)
        t1.metric("AUC", "0,9543")
        t2.metric("Acurácia", "83,72%")
        t3.metric("Recall", "90,00%")

    st.divider()

    st.subheader("Teste: por paciente vs. por imagem")
    df_comp = pd.DataFrame(
        {
            "Métrica": ["Acurácia", "Recall", "AUC"] * 2,
            "Unidade": ["Por paciente (43)"] * 3 + ["Por imagem (13.167)"] * 3,
            "Valor (%)": [
                83.72, 90.00, 95.43,
                70.46, 67.37, 81.72,
            ],
        }
    )
    fig_comp = px.bar(
        df_comp,
        x="Métrica",
        y="Valor (%)",
        color="Unidade",
        barmode="group",
        text="Valor (%)",
        color_discrete_map={
            "Por paciente (43)": COR_AUC,
            "Por imagem (13.167)": COR_ACC,
        },
        template="plotly_dark",
    )
    fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_comp.update_layout(
        yaxis_range=[0, 108],
        legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=50, b=10),
        height=350,
    )
    st.plotly_chart(fig_comp, use_container_width=True, config=PLOTLY_CONFIG)

    st.subheader("Distribuição dos dados por classe")
    df_splits_plot = pd.DataFrame(
        {
            "Split": ["Treino (131 pac.)", "Validação (24 pac.)", "Teste (43 pac.)"] * 2,
            "Classe": ["NonDemented (0)"] * 3 + ["Demented (1)"] * 3,
            "Imagens": [12368, 2800, 4577, 26168, 3312, 8590],
        }
    )
    fig_splits = px.bar(
        df_splits_plot,
        x="Split",
        y="Imagens",
        color="Classe",
        barmode="stack",
        text="Imagens",
        color_discrete_map={
            "NonDemented (0)": COR_NON_DEM,
            "Demented (1)": COR_DEM,
        },
        template="plotly_dark",
    )
    fig_splits.update_traces(texttemplate="%{text:,}", textposition="inside")
    fig_splits.update_layout(
        legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=50, b=10),
        height=340,
    )
    st.plotly_chart(fig_splits, use_container_width=True, config=PLOTLY_CONFIG)

    st.subheader("Auditorias de confundidores e subgrupos (AUC)")
    df_audit = pd.DataFrame(
        {
            "Avaliação": [
                "Somente Idade (direta)",
                "Somente Sexo (M=1, F=0)",
                "Modelo — Subgrupo M (n=15)",
                "Modelo — Geral (n=43)",
                "Modelo — Subgrupo F (n=28)",
            ],
            "AUC": [0.4989, 0.5478, 0.9286, 0.9543, 0.9792],
            "Tipo": ["Confundidor", "Confundidor", "Modelo", "Modelo", "Modelo"],
        }
    )
    fig_audit = go.Figure()
    for _, row in df_audit.iterrows():
        cor = "#F4A261" if row["Tipo"] == "Confundidor" else "#E07A9A"
        fig_audit.add_trace(
            go.Bar(
                y=[row["Avaliação"]],
                x=[row["AUC"]],
                orientation="h",
                marker_color=cor,
                text=f"{row['AUC']:.4f}",
                textposition="outside",
                showlegend=False,
            )
        )
    fig_audit.add_vline(
        x=0.5,
        line_dash="dash",
        line_color="#AAAAAA",
        annotation_text="Acaso (0.50)",
        annotation_position="top",
    )
    fig_audit.update_layout(
        xaxis_range=[0, 1.12],
        xaxis_title="AUC",
        template="plotly_dark",
        margin=dict(l=10, r=20, t=30, b=20),
        height=310,
    )
    st.plotly_chart(fig_audit, use_container_width=True, config=PLOTLY_CONFIG)

    st.divider()

    st.subheader("Auditoria visual (Grad-CAM)")
    st.write(
        "Os mapas Grad-CAM continuam mostrando **atenção relevante no fundo/bordas** em parte dos exemplos. "
        "Na medição exploratória, **62,31%** dos pixels no top-20% de ativação do mapa coincidem com pixels "
        "não escuros da imagem (intensidade > 15) — o que significa que cerca de 38% ainda cai em regiões "
        "escuras. Como não existem máscaras anatômicas no projeto, essa é apenas uma heurística de brilho, "
        "não uma prova de foco dentro do cérebro."
    )
    if GRADCAM_PATH.exists():
        st.image(
            str(GRADCAM_PATH),
            caption="Exemplos de Grad-CAM no conjunto de teste (ferramenta exploratória, não é máscara anatômica).",
            use_container_width=True,
        )
    else:
        st.info(
            "O arquivo `gradcam_test_examples.png` não foi encontrado na pasta do app. "
            "Envie essa imagem para o repositório para que ela apareça aqui."
        )

with tab_limitacoes:
    st.subheader("Limitações")
    st.markdown(
        """
- **Atenção no fundo:** os mapas Grad-CAM mostram ativações fora do tecido cerebral (fundo/bordas), o que pode indicar atalhos visuais (*shortcut learning*).
- **Validação instável e amostra pequena:** a validação tem apenas 24 pacientes (AUC `0,8357`, recall `50,00%`) e o teste tem 43 pacientes em uma única divisão.
- **Subgrupos por sexo:** as AUCs por sexo (28 mulheres e 15 homens) vêm de grupos pequenos e precisam de validação adicional.
- **Sem máscara anatômica:** o recorte por limiar de intensidade (`> 15`) não segmenta o cérebro e a sobreposição de `62,31%` é apenas uma heurística de brilho.
- **Comparação histórica:** os experimentos 01 a 04 usam divisões e avaliação por imagem anteriores e não são diretamente comparáveis ao pipeline 60+ atual.
- **Uso educacional:** o projeto não demonstra generalização clínica e não substitui avaliação médica.
        """
    )
