import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="OASIS Alzheimer MRI Classifier",
    layout="wide",
)

st.title("OASIS Alzheimer MRI Classifier")
st.caption(
    "Classificador experimental de fatias de ressonância magnética com MobileNetV2 e PyTorch, "
    "separação por paciente e auditorias exploratórias com Grad-CAM."
)

st.warning(
    "Aviso ético: projeto educacional e de portfólio. O modelo não possui validação clínica "
    "e não deve ser usado para triagem ou diagnóstico médico."
)

# Paleta limpa que combina bem com o tema escuro
COR_ACC = "#7EA6E0"
COR_RECALL = "#F4A261"
COR_AUC = "#E07A9A"
COR_NON_DEM = "#8ECAE6"
COR_DEM = "#E07A9A"

tab_resumo, tab_timeline, tab_metricas, tab_limitacoes = st.tabs(
    [
        "Resumo e Histórico",
        "Linha do Tempo dos Experimentos",
        "Pipeline 60+ Atual e Auditorias",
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
        "Na base atual, `target=0` corresponde a `NonDemented`. "
        "`target=1` reúne `MildDemented`, `ModerateDemented` e `VeryMildDemented`. "
        "A tarefa classifica imagens/fatias; não é diagnóstico clínico."
    )

    st.subheader("Evolução das métricas nos experimentos")
    st.caption(
        "Os experimentos antigos (01 a 04) pertencem a divisões anteriores por imagem. "
        "O 04 (v2) é avaliado por paciente na base filtrada Age >= 60 — não devem ser comparados diretamente."
    )

    df_hist_num = pd.DataFrame(
        {
            "Experimento": [
                "01. Baseline",
                "02. Crop",
                "03. Padding + rotação",
                "04. Fine-tuning histórico",
                "04 (v2). Pipeline 60+ revisado*",
            ],
            "Acurácia (%)": [82.20, 79.60, 74.70, 82.50, 83.72],
            "Recall Demented (%)": [81.00, 70.25, 63.50, 83.50, 90.00],
            "AUC (%)": [88.76, 88.35, 83.47, 90.96, 95.43],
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
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
        height=420,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    with st.expander("Ver tabela completa do histórico"):
        df_hist = pd.DataFrame(
            {
                "Experimento": [
                    "01. Baseline",
                    "02. Crop",
                    "03. Padding + rotação",
                    "04. Fine-tuning histórico",
                    "04 (v2). Pipeline 60+ revisado*",
                ],
                "Configuração registrada": [
                    "Sem tratamento de bordas",
                    "Recorte automático",
                    "Recorte, padding e aumento de dados",
                    "Data augmentation e fine-tuning",
                    "Teste por paciente",
                ],
                "Acurácia": ["82,20%", "79,60%", "74,70%", "82,50%", "83,72%"],
                "Recall (Demented)": ["81,00%", "70,25%", "63,50%", "83,50%", "90,00%"],
                "AUC": ["0,8876", "0,8835", "0,8347", "0,9096", "0,9543"],
            }
        )
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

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
    st.table(
        pd.DataFrame(
            {"Métrica": ["Acurácia", "Recall (Demented)", "AUC"], "Valor": ["82,20%", "81,00%", "0,8876"]}
        )
    )

    st.subheader("2. Primeira auditoria Grad-CAM")
    st.write(
        "A primeira tentativa teve problema no cálculo de gradientes na rede congelada e foi ajustada "
        "para permitir gradientes durante a inferência. Algumas imagens `Demented` destacavam regiões "
        "centrais, enquanto `NonDemented` mostravam ativações no fundo escuro, levantando a hipótese "
        "de shortcut learning."
    )

    st.subheader("3. Recorte do fundo")
    st.write(
        "Testado recorte por limiar de intensidade para reduzir o fundo preto. "
        "O limiar de intensidade não segmenta anatomicamente o cérebro."
    )
    st.table(
        pd.DataFrame(
            {"Métrica": ["Acurácia", "Recall (Demented)", "AUC"], "Valor": ["79,60%", "70,25%", "0,8835"]}
        )
    )

    st.subheader("4. Auditoria de orientação e aumento de dados")
    st.write(
        "Comparação exploratória da proporção largura/altura das imagens recortadas "
        "(com inconsistência no registro original: o texto cita 200 imagens por classe, "
        "mas as contagens de `Demented` somam 180)."
    )
    st.table(
        pd.DataFrame(
            {
                "Classe": ["NonDemented", "Demented"],
                "Proporção média (L/A)": ["1,41", "1,23"],
                "Horizontais": [173, 133],
                "Verticais": [27, 47],
            }
        )
    )
    st.write("Com padding quadrado, rotações e flips, a AUC registrada foi `0,8347`.")

    st.subheader("5. Confundidores demográficos e migração para execução local")
    st.write(
        "Pacientes sem `CDR` preenchido eram muito mais jovens (idade mediana de 23 anos para `CDR = NaN`). "
        "Uma auditoria anterior registrou AUC de idade de ~`0,83` na base sem filtro. "
        "A base foi então filtrada para `Age >= 60` e `CDR` preenchido, e os caminhos foram adaptados "
        "de `colab_path` para `path`."
    )

    st.subheader("6. Pipeline 60+ anterior (CPU)")
    st.write(
        "Execução histórica registrada com melhor época 1/5 (não representa a versão revisada atual)."
    )
    st.table(
        pd.DataFrame(
            {
                "Métrica": [
                    "Acurácia por paciente",
                    "Recall por paciente",
                    "F1 por paciente",
                    "AUC por paciente",
                    "AUC por imagem",
                ],
                "Valor histórico": ["46,51%", "100,00%", "63,49%", "0,8326", "0,6601"],
            }
        )
    )

with tab_metricas:
    st.subheader("Desempenho no teste atual (Pipeline 60+ revisado)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AUC (por paciente)", "0,9543")
    m2.metric("Recall Demented (paciente)", "90,00%")
    m3.metric("Acurácia (por paciente)", "83,72%")
    m4.metric("AUC (por imagem)", "0,8172")

    st.divider()

    col_g1, col_g2 = st.columns(2)

    with col_g1:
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
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=40, b=10),
            height=380,
        )
        st.plotly_chart(fig_splits, use_container_width=True)

    with col_g2:
        st.subheader("Por paciente vs. por imagem (teste)")
        df_comp = pd.DataFrame(
            {
                "Métrica": [
                    "Acurácia",
                    "Acurácia bal.",
                    "Precisão",
                    "Recall",
                    "F1-score",
                    "AUC",
                ] * 2,
                "Unidade": ["Por paciente (43)"] * 6 + ["Por imagem (13.167)"] * 6,
                "Valor (%)": [
                    83.72, 84.13, 78.26, 90.00, 83.72, 95.43,
                    70.46, 71.82, 84.20, 67.37, 74.85, 81.72,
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
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=40, b=10),
            height=380,
        )
        st.plotly_chart(fig_comp, use_container_width=True)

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
        height=320,
    )
    st.plotly_chart(fig_audit, use_container_width=True)

    st.caption(
        "Validação: melhor checkpoint na época 1/8 (AUC por paciente `0,8357`, early stopping na época 4, "
        "acurácia `75,00%`, recall `50,00%`). Grad-CAM vs. limiar de brilho (`>15`): `62,31%` de sobreposição média "
        "(heurística de brilho, não é máscara anatômica)."
    )

with tab_limitacoes:
    st.subheader("Limitações")
    st.markdown(
        """
- A avaliação atual usa uma única divisão de teste com 43 pacientes.
- Os resultados de AUC por sexo vêm de grupos pequenos e precisam de validação adicional.
- O recorte por intensidade não é uma máscara anatômica e pode manter regiões que não pertencem ao cérebro.
- Grad-CAM é exploratório e não valida foco cerebral exclusivo.
- Resultados históricos usam experimentos e divisões anteriores e não são diretamente comparáveis ao pipeline 60+ atual.
- O desempenho em uma única divisão não demonstra generalização para outros conjuntos de dados.
- O projeto é exclusivamente educacional e não substitui avaliação clínica.
        """
    )
