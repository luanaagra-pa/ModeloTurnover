import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Risco de Turnover", page_icon="📊", layout="centered")

st.markdown(
    """
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    .main-title {
        text-align: center;
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        text-align: center;
        font-size: 0.95rem;
        color: #cfd3ff;
        margin-bottom: 1.6rem;
    }
    .result-box {
        text-align: center;
        padding: 1.5rem;
        border-radius: 16px;
        margin-top: 1.2rem;
    }
    .result-alto {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        color: white;
    }
    .result-medio {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #1a1a2e;
    }
    .result-baixo {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        color: #1a1a2e;
    }
    .result-pct {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .result-label {
        font-size: 1.05rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    .small-note {
        color: #d8dbff;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 0.8rem;
    }
    [data-testid="stWidgetLabel"] {
        color: #ffffff !important;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


NIVEIS_FIXOS = [
    "2 - ESTAGIÁRIO",
    "3 - ASSISTENTE",
    "4 - ANALISTA",
    "5 - COORDENADOR",
    "5 - ESPECIALISTA",
    "6 - GERENTE",
    "7 - DIRETOR",
]

NIVEL_MAP = {
    "2 - ESTAGIÁRIO": 2,
    "3 - ASSISTENTE": 3,
    "4 - ANALISTA": 4,
    "5 - COORDENADOR": 5,
    "5 - ESPECIALISTA": 5,
    "6 - GERENTE": 6,
    "7 - DIRETOR": 7,
}

REFERENCIAS_PADRAO = {
    "2 - ESTAGIÁRIO": 1500.00,
    "3 - ASSISTENTE": 3036.03,
    "4 - ANALISTA": 6518.85,
    "5 - COORDENADOR": 13202.60,
    "5 - ESPECIALISTA": 14252.17,
    "6 - GERENTE": 20198.75,
    "7 - DIRETOR": 39157.23,
}


st.markdown('<div class="main-title">Predição de Risco de Turnover</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Versão alinhada ao pacote interno lgbm_v3_calibrado</div>',
    unsafe_allow_html=True,
)


def safe_import(module_name: str):
    try:
        return __import__(module_name)
    except Exception as exc:
        st.error(f"Erro ao importar '{module_name}': {exc}")
        st.stop()


joblib = safe_import("joblib")
safe_import("sklearn")
safe_import("lightgbm")


@st.cache_resource(show_spinner=False)
def carregar_modelo():
    candidatos = [
        Path("modelo_turnover_lgbm_v3.pkl"),
        Path("modelo_turnover_lgbm_v1.pkl"),
    ]

    caminho_modelo = None
    for candidato in candidatos:
        if candidato.exists():
            caminho_modelo = candidato
            break

    if caminho_modelo is None:
        st.error("Modelo não encontrado. Coloque 'modelo_turnover_lgbm_v3.pkl' ou 'modelo_turnover_lgbm_v1.pkl' na raiz.")
        st.stop()

    try:
        pacote = joblib.load(caminho_modelo)
    except Exception as exc:
        st.error(f"Não foi possível carregar o modelo: {exc}")
        st.stop()

    if not isinstance(pacote, dict):
        st.error("O arquivo do modelo não está no formato esperado.")
        st.stop()

    required = ["model", "columns", "threshold", "mapas_freq"]
    faltando = [k for k in required if k not in pacote]
    if faltando:
        st.error(f"Pacote do modelo incompleto. Faltam as chaves: {faltando}")
        st.stop()

    return pacote, caminho_modelo.name


@st.cache_data(show_spinner=False)
def carregar_referencia_nivel():
    referencia = dict(REFERENCIAS_PADRAO)
    fonte = "padrão"

    try:
        if "referencia_nivel" in st.secrets:
            ref_secrets = dict(st.secrets["referencia_nivel"])
            for chave, valor in ref_secrets.items():
                referencia[str(chave)] = float(valor)
            fonte = "secrets"
    except Exception:
        pass

    caminho_excel = Path("referencia_nivel.xlsx")
    if caminho_excel.exists():
        try:
            df_ref = pd.read_excel(caminho_excel)
            cols = {str(c).strip().lower(): c for c in df_ref.columns}
            if "nível" in cols and "ref_100" in cols:
                nivel_col = cols["nível"]
                ref_col = cols["ref_100"]
                ref_excel = dict(zip(df_ref[nivel_col].astype(str), df_ref[ref_col].astype(float)))
                referencia.update(ref_excel)
                fonte = "excel"
            elif "nivel" in cols and "ref_100" in cols:
                nivel_col = cols["nivel"]
                ref_col = cols["ref_100"]
                ref_excel = dict(zip(df_ref[nivel_col].astype(str), df_ref[ref_col].astype(float)))
                referencia.update(ref_excel)
                fonte = "excel"
        except Exception:
            pass

    for nivel in NIVEIS_FIXOS:
        if nivel not in referencia:
            referencia[nivel] = REFERENCIAS_PADRAO[nivel]

    return referencia, fonte


def check_password():
    senha_correta = None
    try:
        senha_correta = st.secrets.get("general", {}).get("password", None)
    except Exception:
        senha_correta = None

    if not senha_correta:
        return True

    def password_entered():
        if st.session_state.get("password", "") == senha_correta:
            st.session_state["password_ok"] = True
            del st.session_state["password"]
        else:
            st.session_state["password_ok"] = False

    if st.session_state.get("password_ok", False):
        return True

    st.text_input("Digite a senha para acessar", type="password", on_change=password_entered, key="password")

    if "password_ok" in st.session_state and not st.session_state["password_ok"]:
        st.error("Senha incorreta.")

    return False


def media_mapa(mapa: dict) -> float:
    return float(np.mean(list(mapa.values()))) if mapa else 0.0


def normalizar(valor) -> str:
    return str(valor).strip().upper()


def inferir_cargo_padrao(nivel_label: str) -> str:
    m = {
        "2 - ESTAGIÁRIO": "ESTAGIARIO",
        "3 - ASSISTENTE": "ASSISTENTE DE RELACIONAMENTO JR",
        "4 - ANALISTA": "ANALISTA DE RELACIONAMENTO JR",
        "5 - COORDENADOR": "COORDENADOR FINANCEIRO",
        "5 - ESPECIALISTA": "ESPECIALISTA",
        "6 - GERENTE": "GERENTE",
        "7 - DIRETOR": "DIRETOR",
    }
    return m.get(nivel_label, "OUTROS")


def calcular_features_salariais(salario: float, nivel_label: str, referencia_nivel: dict):
    ref_100 = float(referencia_nivel.get(nivel_label, max(salario, 1.0)))
    if ref_100 <= 0:
        ref_100 = max(salario, 1.0)

    dist_mercado = (salario - ref_100) / ref_100
    nivel_vs_mercado = salario / ref_100
    pos_rel_nivel = nivel_vs_mercado

    return ref_100, dist_mercado, nivel_vs_mercado, pos_rel_nivel


def montar_input_para_modelo(
    salario: float,
    tempo_casa_meses: int,
    idade: int,
    vp_label: str,
    nivel_label: str,
    escolaridade: str,
    uf: str,
    sexo: str,
    estado_civil: str,
    vinculo: str,
    referencia_nivel: dict,
    pacote_modelo: dict,
):
    mapas_freq = pacote_modelo.get("mapas_freq", {})
    cargo_map = mapas_freq.get("Cargo", {}) or {}
    vp_map = mapas_freq.get("VP", {}) or {}
    cc_map = mapas_freq.get("Centro de custo", {}) or {}
    escolaridade_map = mapas_freq.get("Escolaridade", {}) or {}

    nivel_num = NIVEL_MAP[nivel_label]
    ref_100, dist_mercado, nivel_vs_mercado, pos_rel_nivel = calcular_features_salariais(
        salario, nivel_label, referencia_nivel
    )

    cargo_default = inferir_cargo_padrao(nivel_label)
    cargo_freq = cargo_map.get(cargo_default, cargo_map.get("OUTROS", media_mapa(cargo_map)))
    vp_freq = vp_map.get(normalizar(vp_label), media_mapa(vp_map))
    cc_default = media_mapa(cc_map)
    escolaridade_freq = escolaridade_map.get(normalizar(escolaridade), media_mapa(escolaridade_map))

    regra_estagiario_24m = bool(pacote_modelo.get("regra_estagiario_24m", False))

    estagio = 1 if (nivel_label == "2 - ESTAGIÁRIO" or normalizar(vinculo) == "ESTAGIO") else 0
    estagio_longo = 1 if (estagio == 1 and tempo_casa_meses >= 24 and regra_estagiario_24m) else 0
    aprendiz_longo = 1 if (normalizar(vinculo) == "JOVEM APRENDIZ" and tempo_casa_meses >= 16) else 0
    prazo_det = 1 if normalizar(vinculo) == "PRAZO DETERMINADO" else 0
    vinculo_pj = 1 if normalizar(vinculo) == "PJ" else 0
    sexo_m = 1 if normalizar(sexo) == "MASCULINO" else 0
    estcivil_solteiro = 1 if normalizar(estado_civil) == "SOLTEIRO" else 0

    uf_n = normalizar(uf)
    uf_rj = 1 if uf_n == "RJ" else 0
    uf_sp = 1 if uf_n == "SP" else 0
    uf_mg = 1 if uf_n == "MG" else 0
    uf_outros = 1 if uf_n not in {"RJ", "SP", "MG"} else 0

    base = {
        "Salário": salario,
        "Tempo de Casa (Meses)": tempo_casa_meses,
        "Idade": idade,
        "Dist_Mercado": dist_mercado,
        "Nivel_vs_Mercado": nivel_vs_mercado,
        "Posição Relativa no Nível": pos_rel_nivel,
        "VP": float(vp_freq),
        "Nível": int(nivel_num),
        "Cargo": float(cargo_freq),
        "Escolaridade": float(escolaridade_freq),
        "Centro de custo": float(cc_default),
        "Salario_por_Tempo": float(salario / max(tempo_casa_meses, 1)),
        "Salario_por_Idade": float(salario / max(idade, 1)),
        "Salario_Log": float(np.log1p(max(salario, 0))),
        "Salario_Cubico": float(salario ** 3),
        "Idade_x_Salario": float(idade * salario),
        "Salario_x_Nivel": float(salario * nivel_num),
        "Tempo_Quadrado": float(tempo_casa_meses ** 2),
        "Tempo_Log": float(np.log1p(max(tempo_casa_meses, 0))),
        "Tempo_x_Idade": float(tempo_casa_meses * idade),
        "Tempo_x_Mercado": float(tempo_casa_meses * nivel_vs_mercado),
        "Posicao_x_Tempo": float(pos_rel_nivel * tempo_casa_meses),
        "Dist_Mercado_Abs": float(abs(dist_mercado)),
        "Dist_x_Posicao": float(dist_mercado * pos_rel_nivel),
        "Dist_x_Tempo_Log": float(dist_mercado * np.log1p(max(tempo_casa_meses, 0))),
        "Nivel_Quadrado": float(nivel_num ** 2),
        "Nivel_x_Posicao": float(nivel_num * pos_rel_nivel),
        "Idade_Quadrado": float(idade ** 2),
        "Risco_Composto": float(abs(dist_mercado) * np.log1p(max(tempo_casa_meses, 0))),
        "Risco_3x": float(abs(dist_mercado) * tempo_casa_meses * max(nivel_num, 1)),
        "Estagnado": int(tempo_casa_meses >= 36 and nivel_num <= 4),
        "Veterano": int(tempo_casa_meses >= 60),
        "Idade_30_40": int(30 <= idade <= 40),
        "Estagio": estagio,
        "Prazo_Det": prazo_det,
        "Estagio_Longo": estagio_longo,
        "Aprendiz_Longo": aprendiz_longo,
        "UF_RJ": uf_rj,
        "UF_SP": uf_sp,
        "UF_MG": uf_mg,
        "UF_OUTROS": uf_outros,
        "Vínculo_PJ": vinculo_pj,
        "Sexo_MASCULINO": sexo_m,
        "EstCivil_Solteiro": estcivil_solteiro,
    }

    colunas_finais = pacote_modelo["columns"]
    X = pd.DataFrame([base])
    for coluna in colunas_finais:
        if coluna not in X.columns:
            X[coluna] = 0.0
    X = X[colunas_finais]

    return X, base, ref_100


def prever_probabilidade(X: pd.DataFrame, pacote_modelo: dict):
    model = pacote_modelo["model"]
    calibrador = pacote_modelo.get("calibrador")
    threshold = float(pacote_modelo.get("threshold", 0.5))

    if calibrador is not None:
        prob = float(calibrador.predict_proba(X)[:, 1][0])
    else:
        prob = float(model.predict_proba(X)[:, 1][0])

    pred = int(prob >= threshold)
    return prob, pred, threshold


def classificar_risco(probabilidade: float):
    if probabilidade >= 0.70:
        return "ALTO RISCO", "result-alto"
    if probabilidade >= 0.40:
        return "RISCO MODERADO", "result-medio"
    return "BAIXO RISCO", "result-baixo"


if not check_password():
    st.stop()

pacote_modelo, nome_arquivo_modelo = carregar_modelo()
referencia_nivel, fonte_referencia = carregar_referencia_nivel()

mapas_freq = pacote_modelo.get("mapas_freq", {})
vp_opcoes = sorted(list((mapas_freq.get("VP", {}) or {}).keys()))
if not vp_opcoes:
    vp_opcoes = [
        "COMERCIAL",
        "FINANCEIRO",
        "GENTE E JURIDICO",
        "PRESIDENCIA",
        "PRODUTO",
        "SAUDE",
        "TECNOLOGIA",
    ]

with st.expander("Informações do modelo", expanded=False):
    st.write({
        "arquivo_carregado": nome_arquivo_modelo,
        "versao_interna": pacote_modelo.get("versao", "desconhecida"),
        "threshold": float(pacote_modelo.get("threshold", 0.5)),
        "regra_estagiario_24m": bool(pacote_modelo.get("regra_estagiario_24m", False)),
        "n_features": len(pacote_modelo.get("columns", [])),
        "fonte_referencia": fonte_referencia,
    })

with st.form("form_turnover"):
    salario = st.number_input("Salário (R$)", min_value=0.0, value=6500.0, step=100.0)
    tempo_casa_meses = st.number_input("Tempo de casa (meses)", min_value=0, value=12, step=1)
    idade = st.number_input("Idade", min_value=14, max_value=100, value=30, step=1)

    vp = st.selectbox("VP", vp_opcoes, index=0)
    nivel = st.selectbox("Nível", NIVEIS_FIXOS, index=2)
    escolaridade = st.selectbox(
        "Escolaridade",
        ["ENSINO MEDIO", "GRADUACAO", "POS_GRADUACAO", "MESTRADO"],
        index=1,
    )
    uf = st.selectbox("UF", ["RJ", "SP", "MG", "OUTROS"], index=0)
    sexo = st.selectbox("Sexo", ["FEMININO", "MASCULINO"], index=0)
    estado_civil = st.selectbox("Estado civil", ["SOLTEIRO", "CASADO", "DIVORCIADO"], index=0)
    vinculo = st.selectbox(
        "Vínculo",
        ["CLT", "ESTAGIO", "JOVEM APRENDIZ", "PJ", "PRAZO DETERMINADO"],
        index=0,
    )

    modo_debug = st.checkbox("Mostrar debug das features", value=False)
    submitted = st.form_submit_button("Calcular risco")

if submitted:
    X, base_dict, ref_100 = montar_input_para_modelo(
        salario=salario,
        tempo_casa_meses=int(tempo_casa_meses),
        idade=int(idade),
        vp_label=vp,
        nivel_label=nivel,
        escolaridade=escolaridade,
        uf=uf,
        sexo=sexo,
        estado_civil=estado_civil,
        vinculo=vinculo,
        referencia_nivel=referencia_nivel,
        pacote_modelo=pacote_modelo,
    )

    prob, pred, threshold = prever_probabilidade(X, pacote_modelo)
    classe, css_class = classificar_risco(prob)

    st.markdown(
        f"""
        <div class="result-box {css_class}">
            <div class="result-pct">{prob * 100:.1f}%</div>
            <div class="result-label">{classe}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div class='small-note'>Threshold do modelo: {threshold:.2f}</div>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Referência do nível", f"R$ {ref_100:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
    with col2:
        st.metric("Distância do mercado", f"{base_dict['Dist_Mercado']:.3f}")
    with col3:
        st.metric("Nível vs mercado", f"{base_dict['Nivel_vs_Mercado']:.3f}")

    if modo_debug:
        st.subheader("Debug das features enviadas ao modelo")
        st.dataframe(X.T, use_container_width=True)
        st.subheader("Base antes do reorder final")
        st.dataframe(pd.DataFrame([base_dict]).T, use_container_width=True)
