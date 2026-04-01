import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
from tensorflow.keras import layers, models

# setting the image dataset 

dataset = "Meta"
img_size = (128, 128)
batch_size = 32

my_model = "Traffic_Sign_Classifier.h5"
num_classes = 43

def make_model():
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])

    # data loading

    data_gen = ImageDataGenerator(rescale=1/255, rotation_range=10, zoom_range=0.1, validation_split=0.2)
    train_data = data_gen.flow_from_directory(dataset, target_size=img_size, batch_size=batch_size, class_mode="categorical", subset="training")
    validation_data = data_gen.flow_from_directory(dataset, target_size=img_size, batch_size=batch_size, class_mode="categorical", subset="validation")

    # compile model

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    model.fit(train_data, validation_data=validation_data, epochs=15, verbose=1)

    model.save(my_model)

