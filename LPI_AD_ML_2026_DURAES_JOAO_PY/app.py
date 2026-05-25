import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template
from datetime import datetime, timedelta

app = Flask(__name__)
pipeline = joblib.load('models/best_pipeline_HistGB.joblib')
df_ref   = pd.read_csv('DataFrames/dataset_spit_v3.csv')

# Mapas de codificação (idênticos ao prioridade_paciente.py)
cols_label = ['fluxograma', 'discriminador', 'ritmo_de_pulso', 'mobilidade',
              'especialidade', 'sala', 'queixa']
mapas = {}
for col in cols_label:
    cats = df_ref[col].value_counts().index.tolist()
    mapas[col] = {cat: i for i, cat in enumerate(cats)}
mapas['sexo']               = {'Masculino': 0, 'Feminino': 1}
mapas['prioridade_clinica'] = {'Vermelho': 0, 'Laranja': 1, 'Amarelo': 2, 'Verde': 3, 'Azul': 4}

pacientes    = []
CORES_ORDEM  = ['vermelho', 'laranja', 'amarelo', 'verde', 'azul']
_next_id     = 1


def codificar(dados: dict) -> pd.DataFrame:
    p = dados.copy()
    p.setdefault('glasgow',          15)
    p.setdefault('glicemia',          0)
    p.setdefault('corpos_cetonicos', -1)
    pefr_val = p.get('pefr')
    p['pefr'] = 1 if (pefr_val is None or str(pefr_val).strip() == '') else 0
    for col, mapa in mapas.items():
        if col in p and isinstance(p[col], str):
            p[col] = mapa.get(p[col], -1)
    return pd.DataFrame([p])


def _criar_paciente(dados: dict, hora_entrada=None) -> dict:
    global _next_id
    df = codificar(dados)
    try:
        prob = float(pipeline.predict_proba(df)[0][1])
    except Exception:
        prob = 0.0
    pac = {
        'id':               _next_id,
        'nome':             dados.get('nome', f'Paciente {_next_id}'),
        'queixa':           dados.get('queixa', ''),
        'prioridade_clinica': str(dados.get('prioridade_clinica', 'verde')).lower(),
        'prob_urgente':     round(prob, 4),
        'hora_entrada':     (hora_entrada or datetime.now()).isoformat(),
    }
    _next_id += 1
    return pac


# ── 10 doentes pré-definidos para simulação (Amarelo) ────────────────────────

SIMULACAO_AMARELO = [
    {"nome": "Manuel",   "idade": 82, "sexo": "Masculino", "prioridade_clinica": "Amarelo",
     "temperatura": 35.9, "dor": 3, "frequencia_respiratoria": 22, "frequencia_cardiaca": 102,
     "oxigenacao": 94.0, "pressao_arterial_sistolica": 105.0, "pressao_arterial_diastolica": 61.0,
     "glasgow": 14, "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Adulto Indisposto", "discriminador": "Sinais de Infeção Clínicos",
     "ritmo_de_pulso": "Regular", "mobilidade": "Cadeira de Rodas",
     "especialidade": "Medicina Interna", "sala": "Sala 2",
     "queixa": "Prostração e desorientação aguda — risco de sépsis"},

    {"nome": "Pedro",    "idade": 19, "sexo": "Masculino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.8, "dor": 2, "frequencia_respiratoria": 26, "frequencia_cardiaca": 115,
     "oxigenacao": 93.0, "pressao_arterial_sistolica": 135.0, "pressao_arterial_diastolica": 80.0,
     "corpos_cetonicos": 0, "pefr": 250,
     "fluxograma": "Dispneia", "discriminador": "Dispneia Aguda Recente",
     "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
     "especialidade": "Medicina de Emergência", "sala": "Sala 3",
     "queixa": "Falta de ar com pieira — asma aguda"},

    {"nome": "Sofia",    "idade": 55, "sexo": "Feminino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.7, "dor": 4, "frequencia_respiratoria": 18, "frequencia_cardiaca": 88,
     "oxigenacao": 97.0, "pressao_arterial_sistolica": 178.0, "pressao_arterial_diastolica": 102.0,
     "glasgow": 14, "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Défice Neurológico Focal", "discriminador": "Inicio Agudo Défice Neurológico",
     "ritmo_de_pulso": "Regular", "mobilidade": "Apoio",
     "especialidade": "Neurologia", "sala": "Sala 3",
     "queixa": "Fraqueza súbita no braço esquerdo e dificuldade em falar"},

    {"nome": "Tiago",    "idade": 67, "sexo": "Masculino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.5, "dor": 5, "frequencia_respiratoria": 24, "frequencia_cardiaca": 112,
     "oxigenacao": 94.0, "pressao_arterial_sistolica": 145.0, "pressao_arterial_diastolica": 90.0,
     "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Edema", "discriminador": "Edema com Dispneia",
     "ritmo_de_pulso": "Irregular", "mobilidade": "Apoio",
     "especialidade": "Cardiologia", "sala": "Sala 2",
     "queixa": "Inchaço nas pernas e falta de ar ao deitar — IC descompensada"},

    {"nome": "Inês",     "idade": 22, "sexo": "Feminino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.5, "dor": 1, "frequencia_respiratoria": 24, "frequencia_cardiaca": 145,
     "oxigenacao": 99.0, "pressao_arterial_sistolica": 150.0, "pressao_arterial_diastolica": 95.0,
     "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Palpitações", "discriminador": "Pulso Incomum Alterado",
     "ritmo_de_pulso": "Irregular", "mobilidade": "Autónomo",
     "especialidade": "Cardiologia", "sala": "Sala 3",
     "queixa": "Coração a disparar — taquicardia supraventricular"},

    {"nome": "Jorge",    "idade": 48, "sexo": "Masculino", "prioridade_clinica": "Amarelo",
     "temperatura": 39.4, "dor": 3, "frequencia_respiratoria": 28, "frequencia_cardiaca": 118,
     "oxigenacao": 92.0, "pressao_arterial_sistolica": 118.0, "pressao_arterial_diastolica": 72.0,
     "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Febre em Adulto", "discriminador": "Febre Alta (>39°C)",
     "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
     "especialidade": "Pneumologia", "sala": "Sala 3",
     "queixa": "Febre há 3 dias, tosse e falta de ar — pneumonia"},

    {"nome": "Maria",    "idade": 74, "sexo": "Feminino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.6, "dor": 5, "frequencia_respiratoria": 16, "frequencia_cardiaca": 78,
     "oxigenacao": 98.0, "pressao_arterial_sistolica": 155.0, "pressao_arterial_diastolica": 85.0,
     "glasgow": 15, "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Traumatismo Craniano", "discriminador": "Mecanismo de Coagulação Alterado",
     "ritmo_de_pulso": "Regular", "mobilidade": "Apoio",
     "especialidade": "Neurocirurgia", "sala": "Sala 3",
     "queixa": "Queda com pancada na cabeça — toma Varfine"},

    {"nome": "Ana",      "idade": 29, "sexo": "Feminino", "prioridade_clinica": "Amarelo",
     "temperatura": 37.1, "dor": 2, "frequencia_respiratoria": 17, "frequencia_cardiaca": 96,
     "oxigenacao": 97.0, "pressao_arterial_sistolica": 125.0, "pressao_arterial_diastolica": 78.0,
     "glasgow": 14, "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Convulsões", "discriminador": "Primeira Convulsão",
     "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
     "especialidade": "Neurologia", "sala": "Sala 2",
     "queixa": "Primeira convulsão tónico-clónica — pós-ictal"},

    {"nome": "Catarina", "idade": 38, "sexo": "Feminino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.9, "dor": 10, "frequencia_respiratoria": 22, "frequencia_cardiaca": 108,
     "oxigenacao": 99.0, "pressao_arterial_sistolica": 160.0, "pressao_arterial_diastolica": 95.0,
     "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Dor Abdominal", "discriminador": "Dor Severa Recente",
     "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
     "especialidade": "Urologia", "sala": "Sala 2",
     "queixa": "Dor lombar irradiada para a virilha — cólica renal"},

    {"nome": "Ricardo",  "idade": 45, "sexo": "Masculino", "prioridade_clinica": "Amarelo",
     "temperatura": 36.4, "dor": 4, "frequencia_respiratoria": 18, "frequencia_cardiaca": 95,
     "oxigenacao": 97.0, "pressao_arterial_sistolica": 112.0, "pressao_arterial_diastolica": 68.0,
     "corpos_cetonicos": 0, "pefr": None,
     "fluxograma": "Vómitos", "discriminador": "Hematemese",
     "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
     "especialidade": "Gastrenterologia", "sala": "Sala 2",
     "queixa": "Vómito com sangue vivo — HDA estabilizada"},
]


# ── Rotas ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/pacientes', methods=['GET'])
def listar_pacientes():
    agora = datetime.now()
    resultado = []
    for p in pacientes:
        hora_entrada = datetime.fromisoformat(p['hora_entrada'])
        tempo_min = (agora - hora_entrada).total_seconds() / 60
        score = p['prob_urgente'] * (1 + tempo_min / 60)
        resultado.append({**p, 'tempo_espera_min': round(tempo_min, 1), 'score': round(score, 4)})
    resultado.sort(key=lambda x: (
        CORES_ORDEM.index(x['prioridade_clinica']) if x['prioridade_clinica'] in CORES_ORDEM else 99,
        -x['score']
    ))
    return jsonify(resultado)


@app.route('/api/pacientes', methods=['POST'])
def adicionar_paciente():
    dados = request.json
    pac = _criar_paciente(dados)
    pacientes.append(pac)
    return jsonify(pac), 201


@app.route('/api/simular', methods=['POST'])
def simular():
    agora = datetime.now()
    adicionados = []
    n = len(SIMULACAO_AMARELO)
    # espalha as chegadas nos últimos 27 minutos (3 min entre cada doente)
    for i, dados in enumerate(SIMULACAO_AMARELO):
        hora = agora - timedelta(minutes=3 * (n - 1 - i))
        pac = _criar_paciente(dados, hora_entrada=hora)
        pacientes.append(pac)
        adicionados.append(pac)
    return jsonify(adicionados), 201


@app.route('/api/limpar', methods=['DELETE'])
def limpar():
    global pacientes, _next_id
    pacientes = []
    _next_id  = 1
    return jsonify({'ok': True})


@app.route('/api/pacientes/<int:pid>', methods=['DELETE'])
def remover_paciente(pid):
    global pacientes
    pacientes = [p for p in pacientes if p['id'] != pid]
    return jsonify({'ok': True})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
