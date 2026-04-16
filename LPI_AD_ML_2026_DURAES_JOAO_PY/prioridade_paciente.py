import joblib
import pandas as pd
from datetime import datetime

# Carregar modelo
pipeline = joblib.load('models/best_pipeline_LogisticRegression.joblib')

print("=== Sistema de Prioridade de Pacientes ===\n")

# --- Paciente de exemplo (pré-preenchido) ---
# sexo: 0 = Masculino, 1 = Feminino

paciente_a = {
    'sexo': 0, 
    'idade': 25,
    'temperatura': 36.5,
    'dor': 3,
    'frequencia_respiratoria': 16,
    'frequencia_cardiaca': 72,
    'oxigenacao': 99.0, # SPO2 excelente
    'prim': 120.0,
    'seg': 80.0,
    'corpos_cetonicos': 0,
    'pefr': None,
    'prioridade_clinica': 'amarelo',
    'fluxograma': '19 - dor abdominal',
    'discriminador': 'dor moderada',
    'ritmo_de_pulso': 'regular',
    'mobilidade': 'autónomo',
    'especialidade': 'medicina',
    'sala': 'sala 1',
    'queixa': 'dor abdominal ligeira',
}

paciente_b = {
    'sexo': 1, 
    'idade': 78, # Idoso (fator de risco)
    'temperatura': 37.2,
    'dor': 5,
    'frequencia_respiratoria': 22, # Respiração acelerada
    'frequencia_cardiaca': 105,   # Taquicardia
    'oxigenacao': 94.0,           # SPO2 baixa para "amarelo"
    'prim': 100.0,                # Tensão arterial mais baixa
    'seg': 65.0,
    'corpos_cetonicos': 0,
    'pefr': None,
    'prioridade_clinica': 'amarelo',
    'fluxograma': '19 - dor abdominal',
    'discriminador': 'dor persistente',
    'ritmo_de_pulso': 'regular',
    'mobilidade': 'cadeira de rodas',
    'especialidade': 'medicina',
    'sala': 'sala 1',
    'queixa': 'dor abdominal aguda com prostração',
}

paciente_c = {
    'sexo': 1,  # Feminino (seguindo a lógica do paciente_b onde Feminino=1)
    'idade': 73, # Extraído de '73.0' no final da linha
    'temperatura': 37.2, # Valor padrão ou não informado na linha (assumindo similar ao B se necessário, ou None)
    'dor': 10, # Extraído do valor '10' antes do '11.0'
    'frequencia_respiratoria': 11.0, # Extraído do valor '11.0'
    'frequencia_cardiaca': 166, # Valor extraído após a tensão arterial
    'oxigenacao': 85.0, # Extraído de '85/49' (neste caso, 85 é a sistólica ou saturação dependendo do contexto do seu CSV)
    'prim': 85.0, # Tensão Arterial Sistólica
    'seg': 49.0, # Tensão Arterial Diastólica
    'corpos_cetonicos': 0,
    'pefr': None,
    'prioridade_clinica': 'vermelho', # Claramente indicado na linha
    'fluxograma': 'insuf. cardíaca',
    'discriminador': 'edema pulmonar agudo',
    'ritmo_de_pulso': 'regular',
    'mobilidade': 'cadeira de rodas',
    'especialidade': 'cardiologia',
    'sala': 'sala 2',
    'queixa': 'ortopneia e edema dos membros inferiores',
}

paciente_d = {
    'sexo': 1, 
    'idade': 34,
    'temperatura': 37.2,
    'dor': 9, # Dor severa/excruciante
    'frequencia_respiratoria': 22, # Ligeira taquipneia por stress/dor
    'frequencia_cardiaca': 110, # Taquicardia compensatória
    'oxigenacao': 97.0,
    'prim': 145.0, # Tensão arterial sistólica elevada (dor)
    'seg': 90.0,
    'corpos_cetonicos': 0,
    'pefr': None,
    'prioridade_clinica': 'laranja', # Muito urgente
    'fluxograma': '11 - feridas e ferimentos',
    'discriminador': 'hemorragia maior incontrolável ou osso exposto',
    'ritmo_de_pulso': 'regular',
    'mobilidade': 'acamado', # Incapaz de deambular
    'especialidade': 'ortopedia',
    'sala': 'sala de emergência',
    'queixa': 'queda de altura com deformidade e exposição óssea na perna direita',
}

# Lista de pacientes para teste
testes = [paciente_a, paciente_b, paciente_c, paciente_d]
nomes = ["João (Amarelo Claro)", "Maria (Amarelo Escuro)", "Carlos (Vermelho)", "Ana (Laranja)"]

print(f"{'Paciente':<25} | {'Probabilidade de Urgência'}")
print("-" * 50)

for i, dados in enumerate(testes):
    df_teste = pd.DataFrame([dados])
    # O pipeline precisa das colunas na ordem correta
    prob = pipeline.predict_proba(df_teste)[0][1]
    print(f"{nomes[i]:<25} | {prob:.4f}")