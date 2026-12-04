import numpy as np
from tensorflow import keras
from tensorflow.keras import utils
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.layers import Conv2D, Dense, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential


def build_cnn():
    """Создать CNN для 10 классов Fashion-MNIST."""
    return Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), padding="same", activation="relu"),
        MaxPooling2D((2, 2), strides=2),
        Conv2D(64, (3, 3), padding="same", activation="relu"),
        MaxPooling2D((2, 2), strides=2),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(10, activation="softmax"),
    ])


def main():
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    # Нормализация и добавление оси каналов
    x_train = np.expand_dims(x_train.astype(np.float32) / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype(np.float32) / 255.0, axis=-1)

    # Преобразование меток в one-hot encoding
    y_train_cat = utils.to_categorical(y_train, 10)
    y_test_cat = utils.to_categorical(y_test, 10)

    model = build_cnn()
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        x_train,
        y_train_cat,
        batch_size=32,
        epochs=12,
        validation_split=0.2,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=2,
                restore_best_weights=True,
            )
        ],
    )

    scores = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Тестовая accuracy на Fashion-MNIST: {scores[1]:.4%}")
    print(f"Тестовая loss на Fashion-MNIST: {scores[0]:.4f}")

    model.save("fashion_mnist_cnn.keras")
    print("Модель сохранена в fashion_mnist_cnn.keras")


if __name__ == "__main__":
    main()