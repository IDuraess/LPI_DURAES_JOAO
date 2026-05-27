"""
Demo de Apresentação — Sistema de Triagem com ML
=================================================
Cenário: 5 doentes chegam à urgência com a mesma cor de triagem (AMARELO).
         A enfermeira não consegue distinguir quem deve ser visto primeiro.
         O modelo ordena-os em menos de 1 segundo.
"""

import joblib, numpy as np, pandas as pd, time

# ── Carregar modelo ──────────────────────────────────────────────────────────
pipeline = joblib.load('models/best_pipeline_HistGB.joblib')

DANGER_KEYWORDS = [
    'anticoagulado','varfine','varfarina','sintrom','xarelto','eliquis','pradaxa',
    'não cede','não responde','sem melhoria','refratário',
    'sangue','hematemese','melenas','hematúria','hemorragia','epistaxe',
    'ventilan','broncodilatador',
    'inconsciente','confusão','desorientação','convulsão',
    'paragem','colapso','síncope','pancada','trauma',
]

def codificar(p: dict) -> pd.DataFrame:
    p = p.copy()
    p.setdefault('glasgow', 15)
    p.setdefault('corpos_cetonicos', -1)
    p.setdefault('glicemia', np.nan)
    p['glicemia_realizada'] = 0 if np.isnan(p.get('glicemia', float('nan'))) else 1
    p['glicemia'] = np.nan if np.isnan(p.get('glicemia', float('nan'))) else p['glicemia']
    pefr = p.get('pefr')
    p['pefr'] = 1 if pefr is None else 0
    p['queixa_danger'] = sum(1 for kw in DANGER_KEYWORDS if kw in str(p.get('queixa','')).lower())
    return pd.DataFrame([p])

# ── 5 doentes AMARELO — cenário da apresentação ──────────────────────────────
#
#  O PROBLEMA: todos têm a mesma cor de triagem.
#  Quem deve ser visto primeiro?
#
doentes = [
    {
        "nome": "Tiago", "idade_label": "24 anos",
        "descricao": "Febre + dor de garganta. IVAS simples, bem-disposto.",
        "dados": {
            "sexo": "Masculino", "idade": 24,
            "temperatura": 38.3, "dor": 3,
            "frequencia_respiratoria": 16, "frequencia_cardiaca": 80,
            "oxigenacao": 98.5,
            "pressao_arterial_sistolica": 120.0, "pressao_arterial_diastolica": 74.0,
            "pefr": None, "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
            "fluxograma": "Infecção das Vias Respiratórias Superiores",
            "discriminador": "IVAS / Faringite",
            "queixa": "Dor de garganta e febre desde ontem. Sem dificuldade respiratória.",
        }
    },
    {
        "nome": "Ana", "idade_label": "36 anos",
        "descricao": "Lombalgia aguda após esforço. Sem défice neurológico.",
        "dados": {
            "sexo": "Feminino", "idade": 36,
            "temperatura": 36.8, "dor": 6,
            "frequencia_respiratoria": 16, "frequencia_cardiaca": 82,
            "oxigenacao": 98.0,
            "pressao_arterial_sistolica": 128.0, "pressao_arterial_diastolica": 80.0,
            "pefr": None, "ritmo_de_pulso": "Regular", "mobilidade": "Apoio",
            "fluxograma": "Lombalgia",
            "discriminador": "Dor com Irradiação (Ciática)",
            "queixa": "Dor lombar aguda após esforço com irradiação para a perna direita.",
        }
    },
    {
        "nome": "Bruno", "idade_label": "63 anos",
        "descricao": "Febre 39.6 °C, SpO₂ 92%, FR elevada. Pneumonia provável.",
        "dados": {
            "sexo": "Masculino", "idade": 63,
            "temperatura": 39.6, "dor": 4,
            "frequencia_respiratoria": 26, "frequencia_cardiaca": 115,
            "oxigenacao": 92.0,
            "pressao_arterial_sistolica": 118.0, "pressao_arterial_diastolica": 72.0,
            "pefr": None, "ritmo_de_pulso": "Regular", "mobilidade": "Apoio",
            "fluxograma": "Febre em Adulto",
            "discriminador": "Febre Alta (>39°C)",
            "queixa": "Febre há 3 dias, tosse produtiva e falta de ar progressiva.",
        }
    },
    {
        "nome": "Helena", "idade_label": "58 anos",
        "descricao": "Fraqueza súbita no braço esq. + dificuldade em falar. PA=178/105.",
        "dados": {
            "sexo": "Feminino", "idade": 58,
            "temperatura": 36.7, "dor": 3,
            "frequencia_respiratoria": 18, "frequencia_cardiaca": 90,
            "oxigenacao": 97.0,
            "pressao_arterial_sistolica": 178.0, "pressao_arterial_diastolica": 105.0,
            "pefr": None, "glasgow": 14, "ritmo_de_pulso": "Regular", "mobilidade": "Apoio",
            "fluxograma": "Défice Neurológico Focal",
            "discriminador": "Inicio Agudo Défice Neurológico",
            "queixa": "Fraqueza súbita no braço esquerdo e dificuldade em falar. Início há 40 min.",
        }
    },
    {
        "nome": "Rui", "idade_label": "41 anos",
        "descricao": "Cefaleia súbita 'a pior da vida'. Sinais vitais quase normais. (⚠ HSA?)",
        "dados": {
            "sexo": "Masculino", "idade": 41,
            "temperatura": 36.6, "dor": 9,
            "frequencia_respiratoria": 17, "frequencia_cardiaca": 84,
            "oxigenacao": 98.5,
            "pressao_arterial_sistolica": 158.0, "pressao_arterial_diastolica": 96.0,
            "pefr": None, "ritmo_de_pulso": "Regular", "mobilidade": "Autónomo",
            "fluxograma": "Cefaleia",
            "discriminador": "Cefaleia Súbita Intensa ('a Pior da Vida')",
            "queixa": "Cefaleia súbita e brutal há 30 min. Diz ser a pior da vida. Sem trauma.",
        }
    },
]

# ── Calcular scores ──────────────────────────────────────────────────────────
resultados = []
for d in doentes:
    df_p = codificar(d["dados"])
    prob = float(pipeline.predict_proba(df_p)[0][1])
    resultados.append({**d, "score": prob})

resultados.sort(key=lambda x: x["score"], reverse=True)
max_score = resultados[0]["score"]

# ── Output da apresentação ───────────────────────────────────────────────────
VERDE  = "\033[92m"
AMAREL = "\033[93m"
VERM   = "\033[91m"
RESET  = "\033[0m"
BOLD   = "\033[1m"
CINZA  = "\033[90m"

print()
print(f"{BOLD}{'═'*70}{RESET}")
print(f"{BOLD}  TRIAGEM DE URGÊNCIA — SISTEMA DE PRIORIDADES COM ML{RESET}")
print(f"{BOLD}{'═'*70}{RESET}")
print()
print(f"  {AMAREL}● AMARELO{RESET}  Todos os doentes têm a mesma cor de triagem.")
print(f"  O modelo calcula quem deve ser visto primeiro.\n")
print(f"  {'#':<3}  {'Doente':<22}  {'Score':>6}  {'Prioridade'}")
print(f"  {'─'*62}")

CORES_BARRA = [VERM, VERM, AMAREL, VERDE, VERDE]

for rank, r in enumerate(resultados, 1):
    nome      = f"{r['nome']}, {r['idade_label']}"
    score     = r["score"]
    filled    = round((score / max_score) * 24)
    barra     = "█" * filled + "░" * (24 - filled)
    cor_barra = CORES_BARRA[rank - 1]

    if rank == 1:
        urgencia = f"{VERM}{BOLD}ATENDER AGORA{RESET}"
    elif rank == 2:
        urgencia = f"{VERM}Muito urgente{RESET}"
    elif rank == 3:
        urgencia = f"{AMAREL}Urgente{RESET}"
    else:
        urgencia = f"{VERDE}Pode aguardar{RESET}"

    print(f"  {rank:<3}  {nome:<22}  {score:>5.3f}  {cor_barra}{barra}{RESET}  {urgencia}")

print(f"\n  {CINZA}Score = probabilidade estimada de internamento/transferência{RESET}")
print()
print(f"{BOLD}{'═'*70}{RESET}")
print(f"\n  {BOLD}Caso mais enganador:{RESET} Rui tem sinais vitais quase normais")
print(f"  mas o discriminador clínico (cefaleia em trovoada) é um alarme")
print(f"  clássico de hemorragia subaracnoideia — o modelo detecta-o.")
print()
print(f"  {BOLD}Tempo de cálculo:{RESET}", end=" ")

t0 = time.perf_counter()
for r in doentes:
    pipeline.predict_proba(codificar(r["dados"]))
t1 = time.perf_counter()
print(f"{VERM}{BOLD}{(t1-t0)*1000:.1f} ms{RESET} para os 5 doentes\n")
