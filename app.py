import streamlit as st
import pandas as pd
import joblib

# carregar modelo
data = joblib.load("obesity_model.joblib")
pipe = data["pipeline"]
le = data["label_encoder"]
round_cols = data["round_cols"]

st.title("Estimativa de Categoria de Peso Corporal 📊")

st.write("Preencha o formulário abaixo e veja a classificação estimada.")

# DICIONÁRIO

# Mapas de exibição -> valores do modelo
gender_map = {
    "Masculino": "Male",
    "Feminino": "Female"
}

yesno_map = {
    "Sim": "yes",
    "Não": "no"
}

caec_map = {
    "Não como entre refeições": "no",
    "Às vezes": "Sometimes",
    "Frequentemente": "Frequently",
    "Sempre": "Always"
}

calc_map = {
    "Não consumo": "no",
    "Às vezes": "Sometimes",
    "Frequentemente": "Frequently",
    "Sempre": "Always"
}

mtrans_map = {
    "Carro": "Automobile",
    "Moto": "Motorbike",
    "Bicicleta": "Bike",
    "Transporte Público": "Public_Transportation",
    "A pé": "Walking"
}

# Tradução do resultado do modelo
label_map = {
    "Insufficient_Weight": "Abaixo do peso",
    "Normal_Weight": "Peso normal",
    "Overweight_Level_I": "Sobrepeso nível I",
    "Overweight_Level_II": "Sobrepeso nível II",
    "Obesity_Type_I": "Obesidade grau I",
    "Obesity_Type_II": "Obesidade grau II",
    "Obesity_Type_III": "Obesidade grau III"
}


# Escalas categóricas -> números usados no modelo

FCVC_map = {
    "Raramente": 1,
    "Às vezes": 2,
    "Sempre": 3
}

NCP_map = {
    "Uma refeição": 1,
    "Duas refeições": 2,
    "Três refeições": 3,
    "Quatro ou mais refeições": 4
}

CH2O_map = {
    "Menos de 1L por dia": 1,
    "Entre 1L e 2L por dia": 2,
    "Mais de 2L por dia": 3
}

FAF_map = {
    "Não faço atividade física": 0,
    "1 a 2 vezes por semana": 1,
    "3 a 4 vezes por semana": 2,
    "5 ou mais vezes por semana": 3
}

TUE_map = {
    "0 a 2h por dia": 0,
    "3 a 5h por dia": 1,
    "Mais de 5h por dia": 2
}

# FORMULÁRIO

with st.form("form_obesity"):

    st.subheader("Perfil básico")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Sexo", ["Masculino", "Feminino"])
        age = st.number_input("Idade (anos)", min_value=10, max_value=80, value=20)

    with col2:
        height = st.number_input("Altura (m)", min_value=1.3, max_value=2.2, step=0.01, value=1.70)
        weight = st.number_input("Peso (kg)", min_value=30.0, max_value=250.0, step=0.1, value=70.0)


    st.markdown("---")
    st.subheader("Alimentação")

    col3, col4 = st.columns(2)

    with col3:
        FAVC = st.selectbox("Consome alimentos muito calóricos com frequência?", ["Sim", "Não"])
        FCVC = st.selectbox("Consumo de vegetais", ["Raramente", "Às vezes", "Sempre"])
        NCP = st.selectbox("Número de refeições por dia", ["Uma refeição", "Duas refeições", "Três refeições", "Quatro ou mais refeições"])

    with col4:
        CAEC = st.selectbox("Come entre refeições?", ["Não como entre refeições", "Às vezes", "Frequentemente", "Sempre"])
        CH2O = st.selectbox("Consumo diário de água", ["Menos de 1L por dia", "Entre 1L e 2L por dia", "Mais de 2L por dia"])
        CALC = st.selectbox("Consumo de álcool", ["Não consumo", "Às vezes", "Frequentemente", "Sempre"])


    st.markdown("---")
    st.subheader("Rotina e hábitos")

    col5, col6 = st.columns(2)

    with col5:
        SMOKE = st.selectbox("Fuma?", ["Sim", "Não"])
        SCC = st.selectbox("Monitora a ingestão calórica?", ["Sim", "Não"])

    with col6:
        FAF = st.selectbox("Frequência de atividade física", ["Não faço atividade física", "1 a 2 vezes por semana", "3 a 4 vezes por semana", "5 ou mais vezes por semana"])
        TUE = st.selectbox("Tempo em dispositivos eletrônicos por dia", ["0 a 2h por dia", "3 a 5h por dia", "Mais de 5h por dia"])


    st.markdown("---")
    st.subheader("Mobilidade")

    MTRANS = st.selectbox("Meio de transporte", ["Carro", "Moto", "Bicicleta", "Transporte Público", "A pé"])


    st.markdown("---")
    st.subheader("Família")
    family_history = st.selectbox("Histórico familiar de sobrepeso?", ["Sim", "Não"])

    st.markdown("---")
    submit = st.form_submit_button("Calcular classificação")

if submit:

    df_input = pd.DataFrame([{
        "Gender": gender_map[gender],
        "Age": age,
        "Height": height,
        "Weight": weight,
        "family_history": yesno_map[family_history],
        "FAVC": yesno_map[FAVC],
        "FCVC": FCVC_map[FCVC],
        "NCP": NCP_map[NCP],
        "CAEC": caec_map[CAEC],
        "SMOKE": yesno_map[SMOKE],
        "CH2O": CH2O_map[CH2O],
        "SCC": yesno_map[SCC],
        "FAF": FAF_map[FAF],
        "TUE": TUE_map[TUE],
        "CALC": calc_map[CALC],
        "MTRANS": mtrans_map[MTRANS]
    }])

    print(df_input)


    # aplicar arredondamento igual ao treino
    for c in round_cols:
        df_input[c] = df_input[c].round().astype(int)

    pred = pipe.predict(df_input)
    classe_original = le.inverse_transform(pred)[0]
    classe_traduzida = label_map.get(classe_original, classe_original)

    st.subheader("Resultado")
    st.success(f"Classificação estimada: **{classe_traduzida}**")

    st.info("Este resultado é apenas informativo e não substitui avaliação médica.")
