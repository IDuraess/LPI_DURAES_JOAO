import os
import numpy as np
import pandas as pd
import joblib
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

# --- Configuração ---
CAMINHO_CSV = 'DataFrames/dataset_urgencias_realista.csv'
N_AMOSTRA = 10
RANDOM_STATE = 42
MODELOS_SUPERVISIONADOS = {
    'LogisticRegression': 'models/best_pipeline_LogisticRegression.joblib',
    'HistGB': 'models/best_pipeline_HistGB.joblib',
    'RandomForest': 'models/best_pipeline_RandomForest.joblib',
}
NOME_FICHEIRO_HTML = 'relatorio_prioridade_doentes.html'

FEATURES_CLINICAS = [
    'sexo', 'idade', 'temperatura', 'dor',
    'frequencia_respiratoria', 'frequencia_cardiaca', 'oxigenacao',
    'prim', 'seg', 'pefr',
    'fluxograma', 'discriminador', 'ritmo_de_pulso',
    'mobilidade', 'especialidade', 'sala', 'queixa',
]


# ---------------------------------------------------------------------------
# Pré-processamento (replica a lógica do notebook)
# ---------------------------------------------------------------------------

def _freq_encode(df, col, fillna=-1):
    cats = df[col].value_counts().index.tolist()
    mapping = {cat: i for i, cat in enumerate(cats)}
    df[col] = df[col].map(mapping).fillna(fillna).astype(int)
    return mapping


def carregar_e_preprocessar(caminho_csv):
    df = pd.read_csv(caminho_csv)

    # Calcular idade a partir das datas
    df['data_nascimento'] = pd.to_datetime(df['data_nascimento'], format='%Y-%m-%d', errors='coerce')
    df['data_urgencia'] = pd.to_datetime(df['data_urgencia'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
    df['idade'] = (df['data_urgencia'] - df['data_nascimento']).dt.days // 365

    # Extrair pressão arterial sistólica/diastólica da coluna "139/92"
    df[['prim', 'seg']] = df['pressao_arterial'].str.extract(r'(\d+)/(\d+)').astype(float)

    # Imputação MICE nas colunas contínuas com missings
    colunas_mice = ['temperatura', 'dor', 'frequencia_respiratoria', 'frequencia_cardiaca', 'oxigenacao']
    imputer = IterativeImputer(max_iter=10, random_state=RANDOM_STATE)
    df[colunas_mice] = imputer.fit_transform(df[colunas_mice])

    # Indicadores de missing binários
    df['corpos_cetonicos'] = df['corpos_cetonicos'].isna().astype(int)
    df['pefr'] = df['pefr'].isna().astype(int)

    # Encodings fixos
    df['sexo'] = df['sexo'].map({'Masculino': 0, 'Feminino': 1})
    df['prioridade_clinica'] = df['prioridade_clinica'].map(
        {'Vermelho': 0, 'Laranja': 1, 'Amarelo': 2, 'Verde': 3, 'Azul': 4}
    )

    # Encodings por frequência — guardar mapas para reverter depois
    mapas = {}
    mapas['fluxograma'] = _freq_encode(df, 'fluxograma', fillna=-1)
    mapas['discriminador'] = _freq_encode(df, 'discriminador', fillna=-1)
    mapas['ritmo_de_pulso'] = _freq_encode(df, 'ritmo_de_pulso', fillna=-1)
    mapas['mobilidade'] = _freq_encode(df, 'mobilidade', fillna=-1)
    mapas['especialidade'] = _freq_encode(df, 'especialidade', fillna=-1)
    mapas['sala'] = _freq_encode(df, 'sala', fillna=-1)
    mapas['queixa'] = _freq_encode(df, 'queixa', fillna=-1)

    # destino_apos_alta → is_urgent
    _freq_encode(df, 'destino_apos_alta', fillna=-1)
    df['is_urgent'] = df['destino_apos_alta'].isin([1, 3, 5]).astype(int)

    # Garantir numérico em prim/seg (já extraídos acima, mas por robustez)
    for col in ['prim', 'seg']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

    return df, mapas


MODELOS_UNSUPERVISED = {
    'scaler':          'models/scaler_unsupervised.joblib',
    'features':        'models/anomaly_features.joblib',
    'isolation_forest':'models/model_isolation_forest.joblib',
    'kmeans_k3':       'models/model_kmeans_k3.joblib',
    'kmeans_k4':       'models/model_kmeans_k4.joblib',
    'kmeans_k5':       'models/model_kmeans_k5.joblib',
    'kmeans_k6':       'models/model_kmeans_k6.joblib',
}


def adicionar_scores_anomalia(df):
    missing = [p for p in MODELOS_UNSUPERVISED.values() if not os.path.exists(p)]
    if missing:
        print(f"Aviso: modelos não supervisionados não encontrados: {missing}")
        print("Execute o notebook para os gerar.")
        return df

    scaler   = joblib.load(MODELOS_UNSUPERVISED['scaler'])
    features = joblib.load(MODELOS_UNSUPERVISED['features'])
    features = [c for c in features if c in df.columns]

    X = df[features].apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.median())
    X_scaled = scaler.transform(X)

    iso = joblib.load(MODELOS_UNSUPERVISED['isolation_forest'])
    s = -iso.decision_function(X_scaled)
    df['anomaly_score_if'] = (s - s.min()) / (s.max() - s.min() + 1e-9)

    for k in [3, 4, 5, 6]:
        km = joblib.load(MODELOS_UNSUPERVISED[f'kmeans_k{k}'])
        dists = np.linalg.norm(X_scaled - km.cluster_centers_[km.predict(X_scaled)], axis=1)
        col = f'anomaly_score_km_k{k}'
        df[col] = (dists - dists.min()) / (dists.max() - dists.min() + 1e-9)

    return df


# ---------------------------------------------------------------------------
# Geração do HTML
# ---------------------------------------------------------------------------

def reverter_mapeamentos(df, mapas):
    df_display = df.copy()

    mapas_reversos = {
        'sexo': {0: 'Masculino', 1: 'Feminino'},
        'prioridade_clinica': {0: 'Vermelho', 1: 'Laranja', 2: 'Amarelo', 3: 'Verde', 4: 'Azul'},
        'is_urgent': {0: 'Não Urgente', 1: 'Urgente'},
        'pefr': {0: 'Teste Realizado', 1: 'Teste Não Realizado'},
        'corpos_cetonicos': {0: 'Valor Presente', 1: 'Valor Ausente (Missing)'},
    }
    for col, m in mapas.items():
        mapas_reversos[col] = {v: k for k, v in m.items()}

    for col, reverse_map in mapas_reversos.items():
        if col in df_display.columns:
            df_display[col] = df_display[col].map(reverse_map).fillna(df_display[col])

    df_display.rename(columns={'prim': 'Pressão Sistólica', 'seg': 'Pressão Diastólica'}, inplace=True)
    return df_display


def gerar_fichas_doentes_html(df_display):
    colunas_info = [
        'nome_doente', 'idade', 'sexo', 'temperatura', 'dor',
        'frequencia_respiratoria', 'frequencia_cardiaca', 'oxigenacao',
        'Pressão Sistólica', 'Pressão Diastólica', 'fluxograma', 'queixa',
        'pefr', 'corpos_cetonicos', 'ritmo_de_pulso', 'mobilidade',
    ]
    html = "<h2>Fichas dos Doentes em Análise</h2><div class='card-container'>"
    for _, doente in df_display.iterrows():
        html += f"<div class='card'><h3>{doente['nome_doente']}</h3><ul>"
        for col in colunas_info:
            if col in doente and pd.notna(doente[col]) and col != 'nome_doente':
                valor = doente[col]
                if isinstance(valor, float):
                    valor = round(valor, 2)
                html += f"<li><strong>{col.replace('_', ' ').title()}:</strong> {valor}</li>"
        html += "</ul></div>"
    html += "</div>"
    return html


def gerar_rankings_html(df_display, scores_info):
    html = "<h2>Rankings de Prioridade por Modelo</h2><div class='rankings-container'>"
    for score_col, info in scores_info.items():
        html += f"<div class='ranking-list'><h3>{info['nome_modelo']}</h3><ol>"
        for _, doente in df_display.sort_values(by=score_col, ascending=info['ascending']).iterrows():
            html += f"<li>{doente['nome_doente']}</li>"
        html += "</ol></div>"
    html += "</div>"
    return html


def gerar_html_completo(df_display, scores_info, n_doentes):
    fichas = gerar_fichas_doentes_html(df_display)
    rankings = gerar_rankings_html(df_display, scores_info)
    return f"""<html>
<head>
    <title>Relatório de Prioridade de Doentes</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 2em; background-color: #f9f9f9; color: #333; }}
        h1 {{ color: #d9534f; text-align: center; }}
        h2 {{ color: #333; border-bottom: 2px solid #d9534f; padding-bottom: 10px; margin-top: 40px; }}
        h3 {{ color: #555; }}
        .card-container, .rankings-container {{ display: flex; flex-wrap: wrap; gap: 20px; justify-content: center; }}
        .card {{ background-color: #fff; border: 1px solid #ddd; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); padding: 15px; width: 300px; }}
        .card h3 {{ margin-top: 0; border-bottom: 1px solid #eee; padding-bottom: 10px; }}
        .card ul {{ list-style-type: none; padding: 0; }}
        .card li {{ padding: 5px 0; }}
        .card li strong {{ color: #d9534f; }}
        .ranking-list {{ background-color: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 15px; width: 220px; text-align: center; }}
        .ranking-list ol {{ padding-left: 20px; text-align: left; }}
        .ranking-list li {{ padding: 4px 0; font-size: 1.1em; }}
    </style>
</head>
<body>
    <h1>Relatório de Análise de Risco de Doentes</h1>
    <p style="text-align: center;">Amostra de <strong>{n_doentes} doentes</strong> com prioridade clínica 'Laranja'.</p>
    {fichas}
    {rankings}
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("A carregar e pré-processar dados...")
    df, mapas = carregar_e_preprocessar(CAMINHO_CSV)

    print("A calcular scores de anomalia (IsolationForest + KMeans)...")
    df = adicionar_scores_anomalia(df)

    df_laranja = df[df['prioridade_clinica'] == 1]
    if len(df_laranja) == 0:
        print("Nenhum doente com prioridade 'Laranja' encontrado.")
        return

    amostra = df_laranja.sample(n=min(N_AMOSTRA, len(df_laranja)), random_state=RANDOM_STATE).copy()
    amostra['nome_doente'] = [f"Doente {i+1}" for i in range(len(amostra))]
    print(f"Amostra de {len(amostra)} doentes selecionada.")

    scores_info = {}

    if 'anomaly_score_if' in amostra.columns:
        scores_info['anomaly_score_if'] = {'nome_modelo': 'Isolation Forest', 'ascending': False}
    for k in [3, 4, 5, 6]:
        col = f'anomaly_score_km_k{k}'
        if col in amostra.columns:
            scores_info[col] = {'nome_modelo': f'KMeans (k={k})', 'ascending': False}

    X_amostra = amostra[FEATURES_CLINICAS]
    for name, path in MODELOS_SUPERVISIONADOS.items():
        if not os.path.exists(path):
            print(f"Aviso: modelo '{name}' não encontrado em '{path}'.")
            continue
        try:
            pipeline = joblib.load(path)
            col = f'score_{name}'
            if hasattr(pipeline, 'predict_proba'):
                amostra[col] = pipeline.predict_proba(X_amostra)[:, 1]
            else:
                amostra[col] = pipeline.predict(X_amostra)
            scores_info[col] = {'nome_modelo': name, 'ascending': False}
        except Exception as e:
            print(f"Erro ao processar modelo {name}: {e}")

    if not scores_info:
        print("Nenhum score gerado — relatório não criado.")
        return

    df_display = reverter_mapeamentos(amostra, mapas)
    html = gerar_html_completo(df_display, scores_info, len(amostra))

    with open(NOME_FICHEIRO_HTML, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"\n========================================================")
    print(f"Relatório HTML gerado com sucesso!")
    print(f"Ficheiro guardado como: {NOME_FICHEIRO_HTML}")
    print(f"========================================================")


if __name__ == '__main__':
    main()
