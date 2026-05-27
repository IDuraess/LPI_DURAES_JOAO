import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import os

# ─── DANGER KEYWORDS (igual ao notebook) ──────────────────────────────────────
DANGER_KEYWORDS = [
    'anticoagulado', 'varfine', 'varfarina', 'sintrom', 'xarelto', 'eliquis', 'pradaxa',
    'não cede', 'não responde', 'sem melhoria', 'refratário',
    'sangue', 'hematemese', 'melenas', 'hematúria', 'hemorragia', 'epistaxe',
    'ventilan', 'broncodilatador',
]

def _queixa_danger(queixa_series):
    return queixa_series.str.lower().apply(
        lambda q: sum(1 for kw in DANGER_KEYWORDS if kw in str(q))
    )

# ─── 6 CASOS LARANJA — todos adultos (≥18 anos) ───────────────────────────────
CASOS = [
    {
        "nome_caso"                  : "Caso 1 — Alergia",
        "fluxograma"                 : "Alergia",
        "discriminador"              : "Edema de língua",
        "sexo"                       : "Feminino",
        "idade"                      : 34,
        "temperatura"                : 37.1,
        "dor"                        : 6,
        "frequencia_cardiaca"        : 112,
        "frequencia_respiratoria"    : 24,
        "oxigenacao"                 : 88.0,
        "pressao_arterial_sistolica" : 105,
        "pressao_arterial_diastolica": 68,
        "pefr"                       : 1,
        "glasgow"                    : 15,
        "glicemia"                   : np.nan,
        "glicemia_realizada"         : 0,
        "corpos_cetonicos"           : np.nan,
        "ritmo_de_pulso"             : "Regular",
        "mobilidade"                 : "Deambula",
        "queixa"                     : "inchaço na face e língua após comer camarão, dificuldade em falar",
    },
    {
        "nome_caso"                  : "Caso 2 — Asma",
        "fluxograma"                 : "Asma, história de",
        "discriminador"              : "Frases entrecortadas",
        "sexo"                       : "Masculino",
        "idade"                      : 22,
        "temperatura"                : 37.4,
        "dor"                        : 5,
        "frequencia_cardiaca"        : 128,
        "frequencia_respiratoria"    : 30,
        "oxigenacao"                 : 87.0,
        "pressao_arterial_sistolica" : 118,
        "pressao_arterial_diastolica": 74,
        "pefr"                       : 0,
        "glasgow"                    : 15,
        "glicemia"                   : np.nan,
        "glicemia_realizada"         : 0,
        "corpos_cetonicos"           : np.nan,
        "ritmo_de_pulso"             : "Regular",
        "mobilidade"                 : "Deambula",
        "queixa"                     : "crise de asma, não responde ao ventilan, dificuldade em falar frases completas",
    },
    {
        "nome_caso"                  : "Caso 3 — Convulsões",
        "fluxograma"                 : "Convulsões",
        "discriminador"              : "Sinais de meningismo",
        "sexo"                       : "Masculino",
        "idade"                      : 28,
        "temperatura"                : 39.6,
        "dor"                        : 8,
        "frequencia_cardiaca"        : 118,
        "frequencia_respiratoria"    : 22,
        "oxigenacao"                 : 96.0,
        "pressao_arterial_sistolica" : 130,
        "pressao_arterial_diastolica": 80,
        "pefr"                       : 1,
        "glasgow"                    : 12,
        "glicemia"                   : np.nan,
        "glicemia_realizada"         : 0,
        "corpos_cetonicos"           : np.nan,
        "ritmo_de_pulso"             : "Regular",
        "mobilidade"                 : "Maca",
        "queixa"                     : "convulsão, rigidez da nuca, manchas na pele, adulto muito quente",
    },
    {
        "nome_caso"                  : "Caso 4 — Diarreia e/ou Vômitos",
        "fluxograma"                 : "Diarréia e/ ou vômitos",
        "discriminador"              : "Prostração, hipotonia",
        "sexo"                       : "Feminino",
        "idade"                      : 19,
        "temperatura"                : 38.9,
        "dor"                        : 7,
        "frequencia_cardiaca"        : 138,
        "frequencia_respiratoria"    : 26,
        "oxigenacao"                 : 96.0,
        "pressao_arterial_sistolica" : 90,
        "pressao_arterial_diastolica": 58,
        "pefr"                       : 1,
        "glasgow"                    : 11,
        "glicemia"                   : np.nan,
        "glicemia_realizada"         : 0,
        "corpos_cetonicos"           : np.nan,
        "ritmo_de_pulso"             : "Regular",
        "mobilidade"                 : "Maca",
        "queixa"                     : "diarreia e vómitos intensos, prostrada, não reage, adulto muito quente",
    },
    {
        "nome_caso"                  : "Caso 5 — Dispneia em Adulto",
        "fluxograma"                 : "Dispnéia em adulto",
        "discriminador"              : "Dor precordial ou cardíaca",
        "sexo"                       : "Feminino",
        "idade"                      : 58,
        "temperatura"                : 36.8,
        "dor"                        : 8,
        "frequencia_cardiaca"        : 48,
        "frequencia_respiratoria"    : 28,
        "oxigenacao"                 : 88.0,
        "pressao_arterial_sistolica" : 95,
        "pressao_arterial_diastolica": 60,
        "pefr"                       : 0,
        "glasgow"                    : 14,
        "glicemia"                   : np.nan,
        "glicemia_realizada"         : 0,
        "corpos_cetonicos"           : np.nan,
        "ritmo_de_pulso"             : "Irregular",
        "mobilidade"                 : "Maca",
        "queixa"                     : "dor no peito intensa, falta de ar após queda, hemorragia pequena no braço",
    },
    {
        "nome_caso"                  : "Caso 6 — Agressão",
        "fluxograma"                 : "Agressão",
        "discriminador"              : "Déficit neurológico agudo",
        "sexo"                       : "Masculino",
        "idade"                      : 45,
        "temperatura"                : 36.5,
        "dor"                        : 9,
        "frequencia_cardiaca"        : 104,
        "frequencia_respiratoria"    : 21,
        "oxigenacao"                 : 97.0,
        "pressao_arterial_sistolica" : 148,
        "pressao_arterial_diastolica": 88,
        "pefr"                       : 1,
        "glasgow"                    : 11,
        "glicemia"                   : np.nan,
        "glicemia_realizada"         : 0,
        "corpos_cetonicos"           : np.nan,
        "ritmo_de_pulso"             : "Regular",
        "mobilidade"                 : "Maca",
        "queixa"                     : "agressão física, dor intensa, alteração súbita da consciência, déficit neurológico agudo",
    },
]

# ─── PRÉ-PROCESSAMENTO ────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "idade", "temperatura", "dor",
    "frequencia_respiratoria", "frequencia_cardiaca",
    "oxigenacao", "pressao_arterial_sistolica", "pressao_arterial_diastolica",
    "pefr", "glasgow", "glicemia", "glicemia_realizada", "corpos_cetonicos",
    "queixa_danger",
]
CATEGORICAL_FEATURES = ["sexo", "fluxograma", "discriminador", "ritmo_de_pulso", "mobilidade"]

def preparar_dataframe(casos):
    df = pd.DataFrame(casos)
    df["queixa_danger"] = _queixa_danger(df["queixa"])
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["queixa"]].copy()
    return X

# ─── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    MODEL_PATH = os.path.join("models", "best_pipeline_HistGB.joblib")

    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERRO] Modelo não encontrado em '{MODEL_PATH}'.")
        print("       Corre primeiro o notebook para gerar o modelo.")
        sys.exit(1)

    pipe   = joblib.load(MODEL_PATH)
    X      = preparar_dataframe(CASOS)
    probas = pipe.predict_proba(X)[:, 1]

    # Ordenar por probabilidade descendente
    ranking = sorted(
        zip(probas, [c["nome_caso"] for c in CASOS]),
        reverse=True
    )

    print("\n  RANKING DE PRIORIDADE — LARANJA (HistGradientBoosting)")
    print("  " + "─" * 52)
    print(f"  {'#':<4} {'Caso':<38} {'P(urgente)'}")
    print("  " + "─" * 52)
    for pos, (prob, nome) in enumerate(ranking, 1):
        barra = "█" * int(prob * 20)
        print(f"  {pos:<4} {nome:<38} {prob:.3f}  {barra}")
    print("  " + "─" * 52 + "\n")

if __name__ == "__main__":
    main()