import pandas as pd
import numpy as np
import time as time
import argparse

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report

start = time.time()

# carregamos os datasets para treino e teste
TRAIN_PATH = "KDDTrain+.txt"
TEST_PATH  = "KDDTest+.txt"

# os datasets não contem o cabeçalho, então definimos os nomes das colunas
COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'attack', 'level'
]

# algoritmo de Seleção Negativa (NSA) inspirado no sistema imunológico
# implementa detectores V (V-Detectors) usando distância Manhattan (L1)
# esses detectores são usados para identificar amostras "não-próprias" (ataques)
# retorna uma lista de detectores, cada detector é um dicionário com chaves:
# - radius: float, o raio até a amostra própria mais próxima (V-detector).
# - center: np.ndarray, o centro do detector
def generate_vdetectors(self_samples: np.ndarray, num_detectors: int, min_vals: np.ndarray,
    max_vals: np.ndarray, self_radius: float, max_tries: int,):

    detectors = []
    dim = self_samples.shape[1]
    tries = 0

    while len(detectors) < num_detectors and tries < max_tries:
        tries += 1

        candidate = np.random.uniform(min_vals, max_vals, size=dim)

        # computamos a distância Manhattan (L1) entre o candidato e todas as amostras próprias
        dists = np.sum(np.abs(self_samples - candidate), axis=1)
        min_dist = np.min(dists)

        # regra de seleção negativa: aceite apenas se estiver longe o suficiente do self
        # se a distância mínima for maior que o raio próprio, isso significa que ele nao esta "dentro do self"
        # logo, podemos aceitá-lo como um detector V
        if min_dist > self_radius:
            detector_radius = float(min_dist)  # V-Detector: radius = distance to nearest self
            detectors.append(
                {
                    "center": candidate,
                    "radius": detector_radius
                }
            )

    print(f"[NSA] Detectors generated: {len(detectors)} (tries: {tries})")
    return detectors


# classifica amostras usando um conjunto de V-detectors
# retorna um array de rótulos previstos:
# - 0 = normal (self)
# - 1 = anomalia/ataque (non-self)
def classify_with_detectors( X: np.ndarray, detectors: list) -> np.ndarray:

    n_samples = X.shape[0]
    y_pred = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        x = X[i]

        # se o ponto estiver dentro do raio de qualquer detector, classificamos como ataque
        for d in detectors:
            dist = np.sum(np.abs(x - d["center"]))  # Manhattan distance
            if dist <= d["radius"]:
                y_pred[i] = 1
                break  # uma vez classificado como ataque, não precisamos verificar outros detectores

    return y_pred

def run(num_detectors: int, self_radius: float):
    
    start = time.time()

    # transformamos os datasets em dataframes pandas
    df_train = pd.read_csv(TRAIN_PATH, names=COLUMNS, sep=",")
    df_test  = pd.read_csv(TEST_PATH,  names=COLUMNS, sep=",")

    def print_dataset_info(df_train=pd.DataFrame, df_test=pd.DataFrame):
        print(f"Train shape: {df_train.shape}")
        print(f"Test  shape: {df_test.shape}")
        print(f"X_train columns: {df_train.columns}")
        print()

    # criamos uma coluna binária de rótulos
    # a coluna de ataque possui o tipo de ataque ou 'normal', convertemos para um rótulo binário
    # 0 = normal, 1 = qualquer ataque
    df_train["binary_label"] = df_train["attack"].apply(lambda x: 0 if x == "normal" else 1)
    df_test["binary_label"] = df_test["attack"].apply(lambda x: 0 if x == "normal" else 1)

    # dividimos o dataframes em duas partes
    # X contem as informacoes do trafego e Y contem o rotulo de "ataque" ou "nao-ataque"
    # podemos pensar como um "sistema linear" aonde x1 + x2 + x3 + ... + xn = y
    DROP_COLS = ["attack", "level"]
    X_train = df_train.drop(columns=DROP_COLS + ["binary_label"])
    y_train = df_train["binary_label"]
    X_test  = df_test.drop(columns=DROP_COLS + ["binary_label"])
    y_test  = df_test["binary_label"]

    print("Initial dataset info:")
    print_dataset_info(X_train, X_test)

    # vamos classificar as colunas entre categoricas e binarias
    # LEMBRETE: informacoes categoricas sao geralmente dados qualitativos, entao neste contexto, strings
    # para fazermos aplicarmos o algoritmo precisamos de dados numericos
    # esses dados categoricos serao codificados (embeddings)
    EMBED_COLS = ["protocol_type", "service", "flag"]
    BINARY_PASS_COLS = ['land', 'logged_in', 'root_shell', 'su_attempted','is_host_login', 'is_guest_login']

    # funcao para reduzir o numero de categorias na coluna 'service'
    # mantemos as n categorias mais frequentes e substituimos as outras por 'other'
    def reduce_col_service(df: pd.DataFrame, n: int) -> pd.DataFrame:
        top_services = df['service'].value_counts().index[:n]
        df = df.copy()
        df['service'] = df['service'].apply(lambda x: x if x in top_services else 'other')
        return df

    X_train_reduced = reduce_col_service(X_train, n=10)
    X_test_reduced  = reduce_col_service(X_test,  n=10)

    print("After reducing 'service' categories:")
    print_dataset_info(X_train_reduced, X_test_reduced)


    # funcao para codificar/criar embeddings simples baseados na frequencia das categorias
    # cada categoria recebe um valor entre 0 e 1 baseado na frequencia
    # categorias mais frequentes recebem valores mais altos
    def embed_categorical(train_df: pd.DataFrame,test_df: pd.DataFrame,col: str):
        # IDEIA: 
        # - normalizar as frequencias para [0, 1].
        # - mapear cada categoria para sua frequencia normalizada.
        freq = train_df[col].value_counts(normalize=True)
        freq = (freq - freq.min()) / (freq.max() - freq.min() + 1e-9) # normaliza para [0, 1]

        # mapeamos as categorias para suas frequencias normalizadas
        train_emb = train_df[col].map(freq).fillna(0.0)
        test_emb  = test_df[col].map(freq).fillna(0.0)

        return train_emb, test_emb

    for col in EMBED_COLS:
        print(f"Embedding column: {col}")
        train_emb, test_emb = embed_categorical(X_train_reduced, X_test_reduced, col)

        X_train_reduced[col + "_emb"] = train_emb
        X_test_reduced[col + "_emb"]  = test_emb



    # vamos remover as colunas categoricas originais e manter apenas as colunas embutidas e numericas
    # colunas binarias serao removidas
    DROP_EMBED_COLS = EMBED_COLS + BINARY_PASS_COLS
    X_train_embed = X_train_reduced.drop(columns=DROP_EMBED_COLS)
    X_test_embed  = X_test_reduced.drop(columns=DROP_EMBED_COLS)

    print("After embedding categorical columns:")
    print_dataset_info(X_train_embed, X_test_embed)

    # redefinimos as colunas embutidas
    EMBEDDED_COLS = ['protocol_type_emb', 'service_emb', 'flag_emb']
    # colunas binarias e embutidas nao serao escaladas pelo Min-Max-Scaler
    EXCLUDE_FROM_SCALING = BINARY_PASS_COLS + EMBEDDED_COLS
    # identificamos apenas as colunas numericas que serao normalizadas
    NUMERIC_COLS = [col for col in X_train_embed.columns if col not in EXCLUDE_FROM_SCALING]

    # as colunas numericas serao processadas com Min-Max Normalization
    # o Min-Max-Scaler eh uma tecnica popular de normalizacao de dados
    # ele transforma os dados para que fiquem dentro de um intervalo especifico, geralmente [0, 1]
    # isso ajuda os modelos de machine learning a serem mais eficientes e a convergirem mais rapidamente
    def process_numerical(X_train: pd.DataFrame, X_test: pd.DataFrame, numeric_cols: list):

        scaler = MinMaxScaler()

        # fazemos o fit apenas nos dados de treino e aplicamos a transformacao nos dois datasets
        X_train_num = scaler.fit_transform(X_train[numeric_cols])
        X_test_num  = scaler.transform(X_test[numeric_cols])

        # convertemos de volta para DataFrame com os indices originais
        X_train_num = pd.DataFrame(X_train_num, columns=numeric_cols, index=X_train.index)
        X_test_num = pd.DataFrame(X_test_num, columns=numeric_cols, index=X_test.index)

        return X_train_num, X_test_num


    X_train_norm, X_test_norm = process_numerical(X_train_embed,X_test_embed,NUMERIC_COLS)

    print("After normalizing numerical columns:")
    print_dataset_info(X_train_norm, X_test_norm)

    # construimos as matrizes finais de features para treino e teste
    # combinamos as colunas normalizadas com as colunas embutidas
    X_train_final = pd.concat([
            X_train_norm,
            X_train_embed.drop(columns=NUMERIC_COLS)
        ],axis=1)

    X_test_final = pd.concat([
            X_test_norm,
            X_test_embed.drop(columns=NUMERIC_COLS)
        ],axis=1)

    print("Final dataset info:")
    print_dataset_info(X_train_final, X_test_final)




    # cria uma mascara booleana para selecionar apenas as amostras normais/self (rotulo 0)
    self_mask = (y_train == 0)
    # extrai as amostras normais/self do conjunto de treino
    self_samples = X_train_final[self_mask].values

    print(f"[NSA] Self samples (normal): {self_samples.shape[0]} samples,"
        f" {self_samples.shape[1]} dimensions.")

    # calcula as estatísticas básicas dos dados de treino
    min_vals = X_train_final.min(axis=0).values
    max_vals = X_train_final.max(axis=0).values
    mean_vals = X_train_final.mean(axis=0).values
    median_vals = X_train_final.median(axis=0).values

    print("[NSA] min_vals (first 10):", min_vals[:10])
    print("[NSA] max_vals (first 10):", max_vals[:10])
    print("[NSA] mean_vals (first 10):", mean_vals[:10])
    print("[NSA] median_vals (first 10):", median_vals[:10])
    print()

    # geração dos V-Detectors usando o algoritmo de Seleção Negativa (NSA)

    detectors = generate_vdetectors(
        self_samples=self_samples,
        num_detectors=num_detectors,
        min_vals=min_vals,
        max_vals=max_vals,
        self_radius=self_radius,
        max_tries=160000
    )

    print(f"[NSA] Total detectors asked: {num_detectors}")
    print(f"[NSA] Self Radius: {self_radius}")
    print(f"[NSA] Total detectors generated: {len(detectors)}")
    if len(detectors) > 0:
        radii = [d["radius"] for d in detectors]
        print(f"[NSA] Radius stats -> mean: {np.mean(radii):.4f},"
            f" min: {np.min(radii):.4f}, max: {np.max(radii):.4f}")
    print()

    # classificação das amostras de teste usando os V-Detectors gerados

    # convertendo o DataFrame final de teste para um array numpy
    X_test_array = X_test_final.values

    y_pred = classify_with_detectors(X_test_array, detectors)

    # matriz de confusão para avaliar o desempenho do classificador
    print("\n[NSA] Confusion Matrix (y_test vs y_pred):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # relatório detalhado de classificação com precisão, recall e F1-score
    print("\n[NSA] Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    end = time.time()
    print(f"[NSA] Total time taken: {end - start:.3f} seconds")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Rodar o NSA com um numero configuravel de detectores e tamanho do raio")
    parser.add_argument("--num-detectors", type=int, help="number of V-detectors to generate")
    parser.add_argument("--self-radius", type=float, help="self radius threshold")
    args = parser.parse_args()

    run(num_detectors=args.num_detectors, self_radius=args.self_radius)