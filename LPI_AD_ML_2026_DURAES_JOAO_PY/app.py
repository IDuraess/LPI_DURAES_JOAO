from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
from datetime import datetime

app = Flask(__name__)
pipeline = joblib.load('models/best_pipeline_LogisticRegression.joblib')

# Lista de pacientes em memória
pacientes = []

CORES_ORDEM = ['vermelho', 'laranja', 'amarelo', 'verde', 'azul']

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
        score = p['prob_urgente'] * tempo_min
        resultado.append({
            **p,
            'tempo_espera_min': round(tempo_min, 1),
            'score': round(score, 4),
        })
    # Ordenar: 1º por prioridade clínica, 2º por score dentro da mesma cor
    resultado.sort(key=lambda x: (CORES_ORDEM.index(x['prioridade_clinica']) if x['prioridade_clinica'] in CORES_ORDEM else 99, -x['score']))
    return jsonify(resultado)

@app.route('/api/pacientes', methods=['POST'])
def adicionar_paciente():
    dados = request.json

    df = pd.DataFrame([{
        'sexo':                    int(dados['sexo']),
        'idade':                   int(dados['idade']),
        'temperatura':             float(dados['temperatura']) if dados.get('temperatura') else None,
        'dor':                     float(dados['dor']) if dados.get('dor') else None,
        'frequencia_respiratoria': float(dados['frequencia_respiratoria']) if dados.get('frequencia_respiratoria') else None,
        'frequencia_cardiaca':     float(dados['frequencia_cardiaca']) if dados.get('frequencia_cardiaca') else None,
        'oxigenacao':              float(dados['oxigenacao']) if dados.get('oxigenacao') else None,
        'prim':                    float(dados['prim']) if dados.get('prim') else None,
        'seg':                     float(dados['seg']) if dados.get('seg') else None,
        'corpos_cetonicos':        float(dados['corpos_cetonicos']) if dados.get('corpos_cetonicos') else None,
        'pefr':                    float(dados['pefr']) if dados.get('pefr') else None,
        'prioridade_clinica':      dados.get('prioridade_clinica'),
        'fluxograma':              dados.get('fluxograma'),
        'discriminador':           dados.get('discriminador'),
        'ritmo_de_pulso':          dados.get('ritmo_de_pulso'),
        'mobilidade':              dados.get('mobilidade'),
        'especialidade':           dados.get('especialidade'),
        'sala':                    dados.get('sala'),
        'queixa':                  dados.get('queixa'),
    }])

    prob = pipeline.predict_proba(df)[0][1]

    paciente = {
        'id':               len(pacientes) + 1,
        'nome':             dados.get('nome', f'Paciente {len(pacientes)+1}'),
        'queixa':           dados.get('queixa', ''),
        'prioridade_clinica': dados.get('prioridade_clinica', 'verde').lower(),
        'prob_urgente':     round(prob, 4),
        'hora_entrada':     datetime.now().isoformat(),
    }
    pacientes.append(paciente)
    return jsonify(paciente), 201

@app.route('/api/pacientes/<int:pid>', methods=['DELETE'])
def remover_paciente(pid):
    global pacientes
    pacientes = [p for p in pacientes if p['id'] != pid]
    return jsonify({'ok': True})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
