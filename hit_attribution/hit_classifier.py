"""Run kwyoke's trained hit classifier: did someone hit the shuttle, and who.

The model is theirs and so is the architecture below - it is transcribed from their
get_sequence_model, layer for layer, because the weights only fit the graph they were
trained in. It is deliberately not reimplemented in torch: rewriting someone's model
in another framework to reuse their weights is how you get output that is wrong in a
way nothing catches. Keras GRUs order their gates differently from torch's, and a
mismatch there produces confident nonsense rather than an error.

So this stage runs on TensorFlow while the shuttle network runs on torch. The two
never meet - one stage writes a CSV and the next reads it - and each keeps the
runtime its weights came in.

tf-keras, not the Keras bundled with TensorFlow 2.20. The checkpoint was written by
Keras 2 in 2022, and Keras 3 changed how a model's variables are named inside a
checkpoint, so the current version cannot find the weights in this file.

Output is three probabilities per window: nothing happened, the near player hit it,
the far player hit it. The third of those is the reason this model was chosen over
every alternative - it can say nobody hit anything, which the shuttle landing at the
end of a rally needs it to.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Both must be set before tf_keras is imported. TF_USE_LEGACY_KERAS routes Keras
# imports to the version that can read this checkpoint; the log level only silences
# the CPU-feature banner TensorFlow prints on every import.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tf_keras as keras  # noqa: E402  (must follow the environment variables)

from .features import N_FEATURES, WINDOW_LEN  # noqa: E402

# What the three output numbers mean, in the order the model produces them.
NO_HIT, NEAR_HIT, FAR_HIT = 0, 1, 2
CLASS_NAMES = ("nohit", "near", "far")

WEIGHTS_PATH = (
    Path(__file__).resolve().parent.parent / "weights" / "kwyoke_hitnet" / "150"
)


def build_hit_classifier() -> keras.Model:
    """The graph the weights were trained in, transcribed from their notebook.

    Dropout is in the list because the saved graph had it, and leaving it out would
    renumber the layers the checkpoint is keyed by. It does nothing at inference.
    """
    inputs = keras.Input((WINDOW_LEN, N_FEATURES))
    x = keras.layers.Dense(32, activation="relu")(inputs)
    x = keras.layers.GRU(32, return_sequences=True)(x)
    x = keras.layers.GRU(32)(x)
    x = keras.layers.Dropout(0.4)(x)
    outputs = keras.layers.Dense(3, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def load_hit_classifier(weights_path: Path = WEIGHTS_PATH) -> keras.Model:
    """The graph with their weights in it.

    assert_existing_objects_matched is the point of this function. Loading a
    checkpoint into a graph that does not match is not an error in TensorFlow - it
    silently leaves the mismatched layers at their random starting values, and the
    model then runs and returns confident nonsense. This raises instead.

    The optimiser state saved alongside the weights is expected to go unrestored, so
    the assertion used is the one that checks what the graph asked for rather than
    the one that checks everything in the file.
    """
    model = build_hit_classifier()
    status = model.load_weights(str(weights_path))
    status.expect_partial()          # the optimiser state is in the file; we skip it
    status.assert_existing_objects_matched()
    return model


def predict_hit_classes(model: keras.Model, windows: np.ndarray) -> np.ndarray:
    """Three probabilities per window: (n_windows, 3), each row summing to one."""
    if len(windows) == 0:
        return np.empty((0, 3))
    return model.predict(windows, verbose=0)
