# LPI_DURAES_JOAO
# LPI_DURAES_JOAO

Repositório contendo um exemplo de Análise Exploratória de Dados (EDA) e preparação para ML
com um dataset de triagem/urgência (`dataset_triagem_5000.csv`).

Conteúdo principal:

- `LPI_AD_ML_2026_DURAES_JOAO_PY/Intro_DA.ipynb` — Notebook Jupyter com EDA, tratamento de missings e feature engineering (limpo para portabilidade: removidas instalações inline e paths absolutos).
- `LPI_AD_ML_2026_DURAES_JOAO_PY/dataset_triagem_5000.csv` — Dados (5002 linhas).

Como executar (passos rápidos)

1. Crie e ative um ambiente virtual Python (recomendado):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instale dependências:

```bash
pip install -r requirements.txt
```

3. Abrir o notebook (recomendado):

```bash
jupyter lab  # ou jupyter-notebook
```

4. Alternativamente, execute o script `Intro_DA.py` (nota: o script usa caminhos relativos na versão do notebook; verifique/ajuste se necessário):

```bash
python LPI_AD_ML_2026_DURAES_JOAO_PY/Intro_DA.py
```

Notas importantes:

- O notebook foi limpo para evitar executar `pip install` dentro das células e remover caminhos absolutos de usuário.

- Se precisar de versões específicas das bibliotecas, edite `requirements.txt` com os pins desejados.

- Se houver problemas para abrir o notebook, verifique se o kernel Python usa o mesmo ambiente onde as dependências foram instaladas.

Contato:

- Autor: João (propriedade deste repositório)