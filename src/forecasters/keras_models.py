import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_tcn_gru_mha_clos(lookback: int = 12, num_edges: int = 32) -> keras.Model:
    """
    Advanced Causal Dilated TCN + GRU + Multi-Head Self-Attention model
    for 32-edge Clos fabric next-step traffic forecasting.
    Uses only built-in Keras layers for seamless .keras save/load.
    """
    inp = keras.Input(shape=(lookback, num_edges), name="edge_history")

    # Residual Causal Dilated TCN Block 1 (dilation=1)
    x = layers.Conv1D(48, kernel_size=3, dilation_rate=1, padding="causal", activation="gelu")(inp)
    x = layers.LayerNormalization()(x)
    res1 = layers.Conv1D(48, kernel_size=1, padding="same")(inp)
    x = layers.Add()([x, res1])

    # Residual Causal Dilated TCN Block 2 (dilation=2)
    x2 = layers.Conv1D(48, kernel_size=3, dilation_rate=2, padding="causal", activation="gelu")(x)
    x2 = layers.LayerNormalization()(x2)
    x = layers.Add()([x, x2])

    # Sequential GRU + Multi-Head Self-Attention
    g = layers.GRU(64, return_sequences=True)(x)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(g, g)
    g = layers.LayerNormalization()(layers.Add()([g, attn]))

    last_step = g[:, -1, :]
    avg_pool = layers.GlobalAveragePooling1D()(g)
    feat = layers.Concatenate()([last_step, avg_pool])
    feat = layers.Dense(64, activation="gelu")(feat)
    feat = layers.Dropout(0.1)(feat)
    out = layers.Dense(num_edges, activation="relu", name="next_edge_loads")(feat)

    return keras.Model(inputs=inp, outputs=out, name="TCN_GRU_MHA_Clos")


def build_tcn_gru_mha_alibaba(
    lookback: int = 12, num_features: int = 25, horizon: int = 6
) -> keras.Model:
    """
    Advanced Causal Dilated TCN + Stacked GRU + Multi-Head Self-Attention
    with Dual Multi-Task RX/TX Heads for multi-horizon Alibaba server forecasting.
    """
    inp = keras.Input(shape=(lookback, num_features), name="alibaba_features")

    # Causal Dilated TCN stack (dilation 1, 2, 4)
    x = layers.Conv1D(48, kernel_size=3, dilation_rate=1, padding="causal", activation="gelu")(inp)
    x = layers.LayerNormalization()(x)
    x_res = layers.Conv1D(48, kernel_size=1, padding="same")(inp)
    x = layers.Add()([x, x_res])

    x2 = layers.Conv1D(48, kernel_size=3, dilation_rate=2, padding="causal", activation="gelu")(x)
    x2 = layers.LayerNormalization()(x2)
    x = layers.Add()([x, x2])

    # Stacked GRU + Multi-Head Self-Attention
    g = layers.GRU(64, return_sequences=True)(x)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(g, g)
    g = layers.LayerNormalization()(layers.Add()([g, attn]))

    last_step = g[:, -1, :]
    avg_pool = layers.GlobalAveragePooling1D()(g)
    rep = layers.Concatenate()([last_step, avg_pool])

    # Dual Multi-Task Heads (RX & TX)
    rx_h = layers.Dense(64, activation="gelu")(rep)
    rx_h = layers.Dropout(0.1)(rx_h)
    rx_out = layers.Dense(horizon, name="rx_head")(rx_h)
    rx_out = layers.Reshape((horizon, 1))(rx_out)

    tx_h = layers.Dense(64, activation="gelu")(rep)
    tx_h = layers.Dropout(0.1)(tx_h)
    tx_out = layers.Dense(horizon, name="tx_head")(tx_h)
    tx_out = layers.Reshape((horizon, 1))(tx_out)

    out = layers.Concatenate(axis=-1, name="rx_tx_horizon")([rx_out, tx_out])
    return keras.Model(inputs=inp, outputs=out, name="TCN_GRU_MHA_Alibaba")
