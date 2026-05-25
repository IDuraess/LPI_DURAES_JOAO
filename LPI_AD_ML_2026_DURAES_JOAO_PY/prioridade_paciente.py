import joblib
import numpy as np
import pandas as pd

_raw_pipeline = joblib.load('models/best_pipeline_LogisticRegression.joblib')

class _Pipeline:
    """Wrapper que garante compatibilidade com modelos treinados com
    colunas entretanto removidas (ex: discriminador_severity)."""
    def __init__(self, pipe):
        self._pipe = pipe
        pre = pipe.named_steps['preprocessor']
        self._needs = set(pre.transformers[0][2]) | set(pre.transformers[1][2])

    def predict_proba(self, X):
        X = X.copy()
        for col in self._needs:
            if col not in X.columns:
                X[col] = 0.0
        return self._pipe.predict_proba(X)

pipeline = _Pipeline(_raw_pipeline)

DANGER_KEYWORDS = [
    'anticoagulado', 'varfine', 'varfarina', 'sintrom', 'xarelto', 'eliquis', 'pradaxa',
    'não cede', 'não responde', 'sem melhoria', 'refratário',
    'sangue', 'hematemese', 'melenas', 'hematúria', 'hemorragia', 'epistaxe',
    'ventilan', 'broncodilatador',
    'inconsciente', 'confusão', 'desorientação', 'convulsão',
    'paragem', 'colapso', 'síncope',
    'pancada', 'trauma',
]


def codificar(paciente: dict) -> pd.DataFrame:
    p = paciente.copy()
    p.setdefault('glasgow', 15)
    p.setdefault('corpos_cetonicos', -1)

    pefr_val = p.get('pefr')
    p['pefr'] = 1 if pefr_val is None else 0

    glicemia_val = p.get('glicemia')
    p['glicemia_realizada'] = 0 if glicemia_val is None else 1
    p['glicemia'] = np.nan if glicemia_val is None else glicemia_val

    queixa = str(p.get('queixa', '')).lower()
    p['queixa_danger'] = sum(1 for kw in DANGER_KEYWORDS if kw in queixa)

    return pd.DataFrame([p])


# =============================================================================
# 10 Doentes Amarelos — Triagem de Manchester
# Ordenados do esperado MENOS urgente para o MAIS urgente.
# O modelo deve refletir esta gradação.
# =============================================================================

# --- Amarelos leves (devem rankear baixo) ------------------------------------

# 1. IVAS simples — jovem saudável, sem critérios de gravidade
# Fluxograma: Infecção das Vias Respiratórias Superiores
# Discriminador: IVAS / Faringite (severity 0.127)
p1 = {
    'sexo': 'Masculino', 'idade': 28,
    'temperatura': 38.2, 'dor': 3,
    'frequencia_respiratoria': 16, 'frequencia_cardiaca': 82,
    'oxigenacao': 98.5,
    'pressao_arterial_sistolica': 122.0, 'pressao_arterial_diastolica': 76.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Infecção das Vias Respiratórias Superiores',
    'discriminador': 'IVAS / Faringite',
    'sexo': 'Masculino', 'ritmo_de_pulso': 'Regular', 'mobilidade': 'Autónomo',
    'queixa': 'Dor de garganta e febre desde ontem. Bem-estar geral mantido.',
}

# 2. ITU não complicada — mulher jovem, afebril, sinais vitais normais
# Fluxograma: Problemas Urinários
# Discriminador: Disúria / ITU (severity 0.087)
p2 = {
    'sexo': 'Feminino', 'idade': 32,
    'temperatura': 37.0, 'dor': 4,
    'frequencia_respiratoria': 15, 'frequencia_cardiaca': 76,
    'oxigenacao': 99.0,
    'pressao_arterial_sistolica': 118.0, 'pressao_arterial_diastolica': 72.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Problemas Urinários',
    'discriminador': 'Disúria / ITU',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Autónomo',
    'queixa': 'Ardor ao urinar e urgência urinária há 2 dias. Sem febre.',
}

# 3. Lombalgia aguda com ciática — adulto activo, sem défice neurológico
# Fluxograma: Lombalgia
# Discriminador: Dor com Irradiação (Ciática) (severity 0.298)
p3 = {
    'sexo': 'Masculino', 'idade': 44,
    'temperatura': 36.7, 'dor': 6,
    'frequencia_respiratoria': 16, 'frequencia_cardiaca': 80,
    'oxigenacao': 98.0,
    'pressao_arterial_sistolica': 130.0, 'pressao_arterial_diastolica': 82.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Lombalgia',
    'discriminador': 'Dor com Irradiação (Ciática)',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Apoio',
    'queixa': 'Dor lombar aguda após esforço com irradiação para a perna direita.',
}

# --- Amarelos médios (risco moderado) ----------------------------------------

# 4. Febre alta com infeção bacteriana provável — idosa, sem critérios de sépsis
# Fluxograma: Febre em Adulto
# Discriminador: Infecção c/ Febre Alta (severity 0.349)
p4 = {
    'sexo': 'Feminino', 'idade': 67,
    'temperatura': 39.8, 'dor': 4,
    'frequencia_respiratoria': 19, 'frequencia_cardiaca': 98,
    'oxigenacao': 96.5,
    'pressao_arterial_sistolica': 125.0, 'pressao_arterial_diastolica': 78.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Febre em Adulto',
    'discriminador': 'Infecção c/ Febre Alta',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Autónomo',
    'queixa': 'Febre alta com calafrios há 24h. Tosse produtiva. Sem dispneia.',
}

# 5. Dor abdominal intensa — provável apendicite inicial, adulto jovem
# Fluxograma: Dor Abdominal
# Discriminador: Dor Abdominal Intensa (severity 0.299)
p5 = {
    'sexo': 'Masculino', 'idade': 22,
    'temperatura': 37.9, 'dor': 7,
    'frequencia_respiratoria': 18, 'frequencia_cardiaca': 102,
    'oxigenacao': 98.0,
    'pressao_arterial_sistolica': 128.0, 'pressao_arterial_diastolica': 80.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Dor Abdominal',
    'discriminador': 'Dor Abdominal Intensa',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Apoio',
    'queixa': 'Dor periumbilical migrou para FID há 6h. Náuseas. Sem diarreia.',
}

# 6. Broncospasmo moderado — asmático jovem, respondendo ao broncodilatador
# Fluxograma: Asma
# Discriminador: Broncospasmo Moderado (severity 0.293)
p6 = {
    'sexo': 'Feminino', 'idade': 19,
    'temperatura': 36.8, 'dor': 2,
    'frequencia_respiratoria': 22, 'frequencia_cardiaca': 108,
    'oxigenacao': 95.0,
    'pressao_arterial_sistolica': 120.0, 'pressao_arterial_diastolica': 74.0,
    'pefr': 310,          # PEFR medido — reduzido mas não crítico
    'corpos_cetonicos': -1,
    'fluxograma': 'Asma',
    'discriminador': 'Broncospasmo Moderado',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Autónomo',
    'queixa': 'Crise asmática com pieira. Melhorou parcialmente com o broncodilatador.',
}

# --- Amarelos escuros (risco elevado — devem rankear alto) -------------------

# 7. Convulsão única resolvida — diabético, pós-ictal a recuperar
# Fluxograma: Convulsões
# Discriminador: Convulsão Única Resolvida (severity 0.341)
p7 = {
    'sexo': 'Masculino', 'idade': 51,
    'temperatura': 36.9, 'dor': 1,
    'frequencia_respiratoria': 18, 'frequencia_cardiaca': 96,
    'oxigenacao': 97.0,
    'pressao_arterial_sistolica': 145.0, 'pressao_arterial_diastolica': 88.0,
    'pefr': None, 'glasgow': 13,   # pós-ictal, confuso mas a recuperar
    'glicemia': 48.0,              # hipoglicemia — provável causa da convulsão
    'corpos_cetonicos': -1,
    'fluxograma': 'Convulsões',
    'discriminador': 'Convulsão Única Resolvida',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Maca',
    'queixa': 'Convulsão tónico-clónica presenciada. Diabético. Confusão pós-ictal.',
}

# 8. Dor torácica isquémica — homem de meia-idade, factores de risco cardíaco
# Fluxograma: Dor Torácica
# Discriminador: Dor Torácica Isquémica (severity 0.586)
p8 = {
    'sexo': 'Masculino', 'idade': 58,
    'temperatura': 36.5, 'dor': 6,
    'frequencia_respiratoria': 18, 'frequencia_cardiaca': 88,
    'oxigenacao': 97.5,
    'pressao_arterial_sistolica': 148.0, 'pressao_arterial_diastolica': 92.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Dor Torácica',
    'discriminador': 'Dor Torácica Isquémica',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Autónomo',
    'queixa': 'Pressão no peito com irradiação para o braço esquerdo há 45 min. HTA e tabagismo.',
}

# 9. Sépsis sem choque — idoso com PA mantida mas critérios de SIRS presentes
# Fluxograma: Sépsis
# Discriminador: Sépsis sem Choque (severity 0.626)
p9 = {
    'sexo': 'Masculino', 'idade': 72,
    'temperatura': 38.9, 'dor': 5,
    'frequencia_respiratoria': 23, 'frequencia_cardiaca': 112,
    'oxigenacao': 94.5,
    'pressao_arterial_sistolica': 108.0, 'pressao_arterial_diastolica': 66.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Sépsis',
    'discriminador': 'Sépsis sem Choque',
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Cadeira de Rodas',
    'queixa': 'Febre, prostração e confusão ligeira. Urina escura há 2 dias. Algaliado.',
}

# 10. Cefaleia em trovoada — pior cefaleia da vida, sem febre (alarme de HSA)
# Fluxograma: Cefaleia
# Discriminador: Cefaleia Súbita Intensa ('a Pior da Vida') (severity 0.649)
# Sinais vitais "bonitos" — este é o doente mais enganador do grupo
p10 = {
    'sexo': 'Masculino', 'idade': 41,
    'temperatura': 36.6, 'dor': 9,
    'frequencia_respiratoria': 17, 'frequencia_cardiaca': 84,
    'oxigenacao': 98.5,
    'pressao_arterial_sistolica': 155.0, 'pressao_arterial_diastolica': 94.0,
    'pefr': None, 'corpos_cetonicos': -1,
    'fluxograma': 'Cefaleia',
    'discriminador': "Cefaleia Súbita Intensa ('a Pior da Vida')",
    'ritmo_de_pulso': 'Regular', 'mobilidade': 'Autónomo',
    'queixa': 'Cefaleia súbita e brutal há 30 min. Diz ser a pior da vida. Sem trauma.',
}

# =============================================================================
# Previsão e ranking
# =============================================================================
casos = [
    ("1  Tiago    28a — IVAS simples",               p1),
    ("2  Sofia    32a — ITU não complicada",          p2),
    ("3  Bruno    44a — Lombalgia c/ ciática",        p3),
    ("4  Helena   67a — Febre alta / infeção",        p4),
    ("5  Diogo    22a — Dor abdominal intensa",       p5),
    ("6  Ana      19a — Broncospasmo moderado",       p6),
    ("7  Paulo    51a — Convulsão / hipoglicemia",    p7),
    ("8  Carlos   58a — Dor torácica isquémica",      p8),
    ("9  António  72a — Sépsis sem choque",           p9),
    ("10 Rui      41a — Cefaleia em trovoada (HSA?)", p10),
]

resultados = []
for nome, dados in casos:
    df_t = codificar(dados)
    try:
        prob     = pipeline.predict_proba(df_t)[0][1]
        q_danger = int(df_t['queixa_danger'].iloc[0])
        resultados.append((nome, prob, q_danger))
    except Exception as e:
        resultados.append((nome, -1, 0))
        print(f"  ERRO em {nome}: {e}")

resultados.sort(key=lambda x: x[1], reverse=True)
validos  = [p for _, p, _ in resultados if p >= 0]
max_prob = max(validos) if validos else 1.0

print("\n=== Triagem Manchester — Amarelos (ranking de prioridade) ===\n")
print(f"{'#':<3} {'Doente':<42} {'Score':<7} {'QDanger':<8} {'Barra'}")
print("─" * 72)
for rank, (nome, prob, q_danger) in enumerate(resultados, 1):
    if prob < 0:
        barra = "ERRO"
    else:
        filled = int((prob / max_prob) * 20)
        barra  = "█" * filled + "░" * (20 - filled)
    print(f"{rank:<3} {nome:<42} {prob:.4f}  {q_danger:<8} {barra}")

print("\nLegenda: Score = probabilidade de internamento/transferência")
print("         QDanger = nº de keywords de alarme na queixa livre")
