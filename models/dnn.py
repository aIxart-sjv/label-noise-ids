from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam


def get_dnn(input_dim, num_classes):
    """
    Returns compiled Deep Neural Network model
    """

    model = Sequential()

    # Input layer
    model.add(Dense(
        128,
        activation="relu",
        input_shape=(input_dim,)
    ))

    model.add(Dropout(0.5))

    # Hidden layer
    model.add(Dense(
        64,
        activation="relu"
    ))

    model.add(Dropout(0.3))

    # Output layer
    model.add(Dense(
        num_classes,
        activation="softmax"
    ))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model