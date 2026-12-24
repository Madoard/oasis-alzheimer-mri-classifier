import streamlit as st
import pandas as pd
import json
import os

# 1. Configuração da página
st.set_page_config(
    page_title="OASIS MRI Auditor",
    page_icon="🧠",
    layout="wide"
)

# 2. Barra lateral fixa
with st.sidebar:
    st.title("🧠 OASIS MRI Auditor")
    st.markdown("Controles de inferência e interpretabilidade.")
    
    threshold = st.slider(
        "Limiar de decisão (Threshold)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Define a probabilidade mínima para classificar como Demented."
    )
    
    mask_bg = st.checkbox("Mascarar fundo preto (remover ruído)", value=True)
    cam_opacity = st.slider("Opacidade do Grad-CAM", 0.0, 1.0, 0.5, 0.05)
    
    st.divider()
    st.caption(
        "⚠️ **Aviso:** Uso estritamente educacional e de portfólio. "
        "Não substitui diagnóstico clínico."
    )

# 3. Cabeçalho principal
st.title("Classificador de Alzheimer (OASIS MRI)")
st.markdown(
    "*MobileNetV2 • Auditoria de vieses, interpretabilidade com Grad-CAM "
    "e validação 60+ sem data leakage.*"
)

# 4. Abas principais
tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Testar Ressonância",
    "📈 Evolução do Projeto",
    "⚖️ Auditoria de Vieses",
    "📋 Metodologia & Limitações"
])

# --- ABA 1: INFERÊNCIA ---
with tab1:
    st.subheader("Inferência e Mapa de Calor (Grad-CAM)")
    
    modelo_existe = os.path.exists("modelo_60mais.pth")
    
    if not modelo_existe:
        st.info(
            "🚧 **Treinamento em andamento:** o arquivo `modelo_60mais.pth` ainda "
            "não foi adicionado a este repositório. Assim que o treino finalizar "
            "e o arquivo for enviado, a inferência com Grad-CAM será ativada aqui."
        )
    
    uploaded_file = st.file_uploader(
        "Envie uma fatia de ressonância magnética (PNG, JPG ou JPEG)",
        type=["png", "jpg", "jpeg"]
    )
    
    col_ex1, col_ex2, _ = st.columns([1, 1, 2])
    with col_ex1:
        st.button("Testar exemplo NonDemented", disabled=not modelo_existe)
    with col_ex2:
        st.button("Testar exemplo Demented", disabled=not modelo_existe)
        
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Imagem carregada", width=280)
        if not modelo_existe:
            st.warning("Aguardando upload de `modelo_60mais.pth` para gerar a previsão.")

# --- ABA 2: EVOLUÇÃO ---
with tab2:
    st.subheader("Linha do Tempo dos Experimentos")
    
    exp_data = pd.DataFrame({
        "Experimento": [
            "Exp 1 — Baseline",
            "Exp 2 — Crop",
            "Exp 3 — Pad + Rot",
            "Exp 4 — 60+ por Paciente"
        ],
        "Configuração": [
            "Sem recorte, base congelada",
            "Recorte cerebral (threshold=15)",
            "Padding quadrado + rotação",
            "Age >= 60, CDR preenchido, split por patient_id"
        ],
        "AUC": [0.8883, 0.8813, 0.8427, None],
        "Principal Achado": [
            "Shortcut learning no fundo preto",
            "Sinais de overfitting",
            "Grad-CAM entrou no cérebro",
            "Validação final sem data leakage"
        ]
    })
    
    st.dataframe(exp_data, use_container_width=True, hide_index=True)
    
    chart_data = exp_data.dropna(subset=["AUC"]).set_index("Experimento")[["AUC"]]
    st.bar_chart(chart_data)

# --- ABA 3: AUDITORIA DE VIESES ---
with tab3:
    st.subheader("Auditoria de Vieses & Métricas por Paciente")
    
    metrics_path = "mobilenetv2_patient_test_metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        st.json(metrics)
    else:
        st.info(
            "Aguardando `mobilenetv2_patient_test_metrics.json` para exibir "
            "as métricas reais de auditoria (AUC paciente, só idade e sexo F/M)."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("AUC Modelo (Paciente)", "—")
        c2.metric("AUC Só Idade", "—")
        c3.metric("AUC Sexo = F", "—")
        c4.metric("AUC Sexo = M", "—")

# --- ABA 4: METODOLOGIA ---
with tab4:
    st.subheader("Pipeline & Limitações Conhecidas")
    st.markdown("""
    **Fluxo do Pipeline:**
    1. **Filtro Clínico:** Pacientes com `Age >= 60` e score `CDR` preenchido.
    2. **Prevenção de *Data Leakage*:** Split estrito por `patient_id` (treino, validação e teste nunca se sobrepõem).
    3. **Pré-processamento:** Recorte e *padding* quadrado para isolar o cérebro.
    4. **Modelo:** `MobileNetV2` com *fine-tuning* em PyTorch (CUDA).
    5. **Interpretabilidade:** Mapas de calor com **Grad-CAM** e auditoria demográfica.

    **Limitações Conhecidas:**
    * Projeto desenvolvido exclusivamente para fins educacionais e de portfólio.
    * Não deve ser utilizado para triagem ou diagnóstico médico real.
    """)
