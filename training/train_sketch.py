"""Train a compact CPU-friendly CNN for the eight Quick, Draw! categories."""
from pathlib import Path
import argparse, json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def build_model(num_classes=8):
    import tensorflow as tf
    model=tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28,28,1)),
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(32,3,padding="same",activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64,3,padding="same",activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128,activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(num_classes,activation="softmax")
    ])
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    data=np.load(ROOT/"datasets"/"processed"/"quickdraw_28x28.npz")
    model=build_model()
    callbacks=[]
    import tensorflow as tf
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy",patience=3,restore_best_weights=True),
               tf.keras.callbacks.ModelCheckpoint(ROOT/"models"/"sketch_cnn.keras",monitor="val_accuracy",save_best_only=True)]
    model.fit(data["x_train"],data["y_train"],validation_data=(data["x_val"],data["y_val"]),
              epochs=args.epochs,batch_size=args.batch_size,callbacks=callbacks,verbose=1)
    print("Model saved to models/sketch_cnn.keras")

if __name__=="__main__": main()
