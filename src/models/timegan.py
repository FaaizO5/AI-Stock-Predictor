"""TimeGAN — the research contribution (§7.5, FR-7), Yoon et al. (2019).

A from-scratch Keras implementation of TimeGAN's five networks:

    embedder      : real sequence  -> latent
    recovery      : latent         -> reconstructed real sequence
    generator     : random noise   -> latent
    supervisor    : latent         -> next-step latent (learns temporal dynamics)
    discriminator : latent         -> real / synthetic logit

Trained in three phases (autoencoder -> supervised -> joint adversarial), as in
the paper. Per the plan this is **trained on Colab/Kaggle GPU**, not locally; the
``iterations`` arg lets the test-suite run a tiny CPU smoke to validate shapes and
the forward/forecast path. With only ~3k daily samples the GAN may underperform
the LSTM — an acceptable, reportable result (§7.5 / R-1).

Forecasting use: embed the input window, let the supervisor roll one step forward
in latent space, recover, and read the next-day close (converted from scaled units
back to index points via the feature scaler). The comparison itself is the thesis
contribution, regardless of whether the GAN wins on raw accuracy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import CONFIG, seed_everything
from src.features.scaling import TrainOnlyScaler
from src.models.base import Predictor


class TimeGANPredictor(Predictor):
    name = "timegan"

    def __init__(self, scaler: TrainOnlyScaler, close_index: int,
                 variant: str = "price_only", iterations: int | None = None) -> None:
        self.scaler = scaler
        self.close_index = close_index
        self.variant = variant
        self.name = f"timegan_{variant}"
        cfg = CONFIG["models"]["timegan"]
        self.hidden_dim = cfg["hidden_dim"]
        self.num_layers = cfg["num_layers"]
        self.batch_size = cfg["batch_size"]
        self.lr = cfg["learning_rate"]
        self.iterations = cfg["iterations"] if iterations is None else iterations
        self._nets: dict | None = None
        self._window = None
        self._n_features = None

    # --- network construction -------------------------------------------------
    def _rnn(self, out_dim: int, name: str, activation: str = "sigmoid"):
        from tensorflow.keras import layers, models
        m = models.Sequential(name=name)
        for i in range(self.num_layers):
            m.add(layers.GRU(self.hidden_dim, return_sequences=True,
                             name=f"{name}_gru{i}"))
        m.add(layers.Dense(out_dim, activation=activation, name=f"{name}_out"))
        return m

    def _build(self, window: int, n_features: int) -> dict:
        seed_everything()
        h = self.hidden_dim
        return {
            "embedder": self._rnn(h, "embedder"),
            "recovery": self._rnn(n_features, "recovery"),
            "generator": self._rnn(h, "generator"),
            "supervisor": self._rnn(h, "supervisor"),
            "discriminator": self._rnn(1, "discriminator", activation="linear"),
        }

    # --- training -------------------------------------------------------------
    def fit(self, X_train, y_train=None, X_val=None, y_val=None) -> "TimeGANPredictor":
        import tensorflow as tf

        X = np.asarray(X_train, dtype=np.float32)
        self._window, self._n_features = X.shape[1], X.shape[2]
        self._nets = self._build(self._window, self._n_features)
        nets = self._nets

        mse = tf.keras.losses.MeanSquaredError()
        bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        # One optimizer per CONSISTENT variable set. Reusing an optimizer across
        # different variable sets breaks Keras 2.15 slot tracking, so phase-2
        # supervised training gets its own optimizer (opt_s), distinct from the
        # joint generator+supervisor optimizer (opt_g) used in phase 3.
        opt_e = tf.keras.optimizers.Adam(self.lr)   # embedder + recovery (phases 1 & 3)
        opt_s = tf.keras.optimizers.Adam(self.lr)   # supervisor only (phase 2)
        opt_g = tf.keras.optimizers.Adam(self.lr)   # generator + supervisor (phase 3)
        opt_d = tf.keras.optimizers.Adam(self.lr)   # discriminator (phase 3)

        ds = (tf.data.Dataset.from_tensor_slices(X)
              .shuffle(min(len(X), 1024), seed=42)
              .batch(self.batch_size, drop_remainder=False)
              .repeat())
        it = iter(ds)

        def noise(b):
            return tf.random.uniform((b, self._window, self._n_features), dtype=tf.float32)

        # Phase 1 — embedding/recovery autoencoder.
        for _ in range(self.iterations):
            xb = next(it)
            with tf.GradientTape() as tape:
                h = nets["embedder"](xb, training=True)
                x_tilde = nets["recovery"](h, training=True)
                e_loss = mse(xb, x_tilde)
            vars_ = nets["embedder"].trainable_variables + nets["recovery"].trainable_variables
            opt_e.apply_gradients(zip(tape.gradient(e_loss, vars_), vars_))

        # Phase 2 — supervised next-step dynamics in latent space.
        for _ in range(self.iterations):
            xb = next(it)
            with tf.GradientTape() as tape:
                h = nets["embedder"](xb, training=True)
                h_sup = nets["supervisor"](h, training=True)
                s_loss = mse(h[:, 1:, :], h_sup[:, :-1, :])
            vars_ = nets["supervisor"].trainable_variables
            opt_s.apply_gradients(zip(tape.gradient(s_loss, vars_), vars_))

        # Phase 3 — joint adversarial training.
        for _ in range(self.iterations):
            xb = next(it)
            b = tf.shape(xb)[0]
            # Generator + supervisor + embedder (reconstruction) step.
            with tf.GradientTape() as tape:
                z = noise(b)
                e_hat = nets["generator"](z, training=True)
                h_hat = nets["supervisor"](e_hat, training=True)
                y_fake = nets["discriminator"](h_hat, training=True)
                g_adv = bce(tf.ones_like(y_fake), y_fake)

                h = nets["embedder"](xb, training=True)
                h_sup = nets["supervisor"](h, training=True)
                g_sup = mse(h[:, 1:, :], h_sup[:, :-1, :])

                x_hat = nets["recovery"](h_hat, training=True)
                # Moment matching (mean/var) between real and synthetic.
                m_loss = (tf.reduce_mean(tf.abs(tf.math.reduce_mean(x_hat, 0)
                                                - tf.math.reduce_mean(xb, 0)))
                          + tf.reduce_mean(tf.abs(tf.math.reduce_std(x_hat, 0)
                                                  - tf.math.reduce_std(xb, 0))))
                g_loss = g_adv + 100.0 * tf.sqrt(g_sup) + 100.0 * m_loss
            g_vars = (nets["generator"].trainable_variables
                      + nets["supervisor"].trainable_variables)
            opt_g.apply_gradients(zip(tape.gradient(g_loss, g_vars), g_vars))

            # Embedder/recovery refinement with supervised term.
            with tf.GradientTape() as tape:
                h = nets["embedder"](xb, training=True)
                x_tilde = nets["recovery"](h, training=True)
                h_sup = nets["supervisor"](h, training=True)
                e_loss = 10.0 * tf.sqrt(mse(xb, x_tilde)) + 0.1 * mse(h[:, 1:, :], h_sup[:, :-1, :])
            e_vars = (nets["embedder"].trainable_variables
                      + nets["recovery"].trainable_variables)
            opt_e.apply_gradients(zip(tape.gradient(e_loss, e_vars), e_vars))

            # Discriminator step.
            with tf.GradientTape() as tape:
                z = noise(b)
                e_hat = nets["generator"](z, training=False)
                h_hat = nets["supervisor"](e_hat, training=False)
                h_real = nets["embedder"](xb, training=False)
                y_fake = nets["discriminator"](h_hat, training=True)
                y_real = nets["discriminator"](h_real, training=True)
                d_loss = bce(tf.ones_like(y_real), y_real) + bce(tf.zeros_like(y_fake), y_fake)
            d_vars = nets["discriminator"].trainable_variables
            opt_d.apply_gradients(zip(tape.gradient(d_loss, d_vars), d_vars))

        return self

    # --- forecasting ----------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._nets is None:
            raise RuntimeError("TimeGANPredictor.fit must be called before predict")
        import tensorflow as tf

        X = np.asarray(X, dtype=np.float32)
        h = self._nets["embedder"](X, training=False)
        h_sup = self._nets["supervisor"](h, training=False)
        # Roll one step: append the predicted next latent, recover, read close.
        h_next = tf.concat([h[:, 1:, :], h_sup[:, -1:, :]], axis=1)
        x_rec = self._nets["recovery"](h_next, training=False).numpy()
        close_scaled = x_rec[:, -1, self.close_index]

        # Invert the close FEATURE scaling (not the target scaler) to index points.
        cmin = self.scaler.feature_min[self.close_index]
        cmax = self.scaler.feature_max[self.close_index]
        return close_scaled * (cmax - cmin) + cmin

    # --- persistence ----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        if self._nets is None:
            raise RuntimeError("nothing to save; model not trained")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for name, net in self._nets.items():
            net.save_weights(str(path / f"{name}.weights.h5"))

    def load(self, path: str | Path, window: int, n_features: int) -> "TimeGANPredictor":
        self._window, self._n_features = window, n_features
        self._nets = self._build(window, n_features)
        # Build network variables with a dummy forward pass before loading weights.
        import numpy as _np
        dummy = _np.zeros((1, window, n_features), dtype=_np.float32)
        for net in self._nets.values():
            net(dummy)
        for name, net in self._nets.items():
            net.load_weights(str(Path(path) / f"{name}.weights.h5"))
        return self
