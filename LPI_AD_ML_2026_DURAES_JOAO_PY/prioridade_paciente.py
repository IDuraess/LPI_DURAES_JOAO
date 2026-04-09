import joblib
import pandas as pd
from datetime import datetime

# Carregar modelo
pipeline = joblib.load('models/best_pipeline_HistGB.joblib')

print("=== Sistema de Prioridade de Pacientes ===\n")

# --- Paciente de exemplo (pré-preenchido) ---
# sexo: 0 = Masculino, 1 = Feminino
paciente = {
    'sexo':                    0,        # Masculino
    'idade':                   55,
    'temperatura':             35.6,
    'dor':                     5,
    'frequencia_respiratoria': 16,
    'frequencia_cardiaca':     86,
    'oxigenacao':              98.0,
    'prim':                    80.0,     # pressão arterial sistólica
    'seg':                     66.0,     # pressão arterial diastólica
    'corpos_cetonicos':        None,
    'pefr':                    None,
    'prioridade_clinica':      'amarelo',
    'fluxograma':              '19 - dor abdominal',
    'discriminador':           None,
    'ritmo_de_pulso':          'regular',
    'mobilidade':              'cadeira de rodas',
    'especialidade':           'cirurgia',
    'sala':                    'pequena cirurgia',
    'queixa':                  'dor abdominal',
}

# Hora de entrada: usa a hora atual
hora_entrada = datetime.now()

print(f"Paciente: {paciente['queixa']} | Idade: {paciente['idade']} | Prioridade: {paciente['prioridade_clinica']}")
print(f"Hora de entrada: {hora_entrada.strftime('%H:%M:%S')}")
print("\nA calcular score de prioridade em tempo real... (Ctrl+C para parar)\n")

df_paciente = pd.DataFrame([paciente])
prob_urgente = pipeline.predict_proba(df_paciente)[0][1]

print(f"Probabilidade de urgência: {prob_urgente}\n")
print(f"{'Tempo de espera':<20} {'Score de Prioridade'}")
print("-" * 40)

try:
    import time
    while True:
        agora = datetime.now()
        tempo_espera_min = (agora - hora_entrada).total_seconds() / 60
        score = prob_urgente * tempo_espera_min

        print(f"{tempo_espera_min:>8.1f} min       {score:>10.4f}", end='\r')
        time.sleep(1)
except KeyboardInterrupt:
    agora = datetime.now()
    tempo_espera_min = (agora - hora_entrada).total_seconds() / 60
    score = prob_urgente * tempo_espera_min
    print(f"\n\n=== Resultado Final ===")
    print(f"Probabilidade de urgência : {prob_urgente}")
    print(f"Tempo de espera           : {tempo_espera_min:.1f} minutos")
    print(f"Score de prioridade       : {score:.4f}")
