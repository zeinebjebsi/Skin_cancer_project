#importation des biblio
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

#Affichage de la version de TensorFlow utilisée.
print("✅ TensorFlow version:", tf.__version__)


# ====== CHEMINS ======
data_path = "./"
#meta contient les infos des images 
meta = pd.read_csv("./HAM10000_metadata.csv")
dirs = ["./HAM10000_images"]

#Fonction qui construit le chemin complet de chaque image et retourne none si l image est inoutrouvable

def get_image_path(img_name):
    for d in dirs:
        p = os.path.join(d, img_name + ".jpg")
        if os.path.exists(p):
            return p
    return None

#Ajoute la colonne contenant les chemins réels des images.
meta['path'] = meta['image_id'].apply(get_image_path)
meta = meta.dropna(subset=['path'])
#label = colonne contenant la maladie (dx = diagnostic).
meta['label'] = meta['dx'] 

print("✅ Images trouvées :", len(meta))


# ====== SPLIT STRATIFIÉ ======

#70% pour l’entraînement/15% validation, 15% test
#stratify = garde le même pourcentage de chaque classe
train_df, temp = train_test_split(meta, test_size=0.30, stratify=meta['label'], random_state=42)
val_df, test_df = train_test_split(temp, test_size=0.50, stratify=temp['label'], random_state=42)

print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))


# ====== CLASS WEIGHTS ======
#pour corriger le déséquilibre entre classes
#Calcule automatiquement un poids pour donner plus d’importance aux classes rares.
classes = np.unique(train_df['label'])
weights = compute_class_weight('balanced', classes=classes, y=train_df['label'])
class_weights = {i: float(w) for i,w in enumerate(weights)}


# ====== DATA GENERATORS ======
IMG_SIZE = (224,224)
BATCH_SIZE = 32
#Charge les images + augmentation pour éviter l’overfitting.
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=(0.8,1.2)
).flow_from_dataframe(train_df, x_col='path', y_col='label', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical')
#preprocess_input = normalisation pour EfficientNet.
#Validation + Test sans augmentation
val_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_dataframe(
    val_df, x_col='path', y_col='label', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)

test_gen = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_dataframe(
    test_df, x_col='path', y_col='label', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)


CLASS_INDICES = train_gen.class_indices


# ====== MODELE EFFICIENTNET ======
#charger  EfficientNet pré-entraîné.
base = EfficientNetB0(include_top=False, weights='imagenet', input_shape=(224,224,3))
base.trainable = False
#On ajoute notre propre "tête" de classification.
inputs = layers.Input(shape=(224,224,3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.2)(x)
#softmax --> classification multi-classes.
outputs = layers.Dense(len(CLASS_INDICES), activation='softmax')(x)

model = models.Model(inputs, outputs)

#Optimiseur Adam, loss adaptée à classification multi-classes.
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()


# ====== ENTRAINEMENT (HEAD ONLY) ======
ckpt_path = "/kaggle/working/effnetb0_head.h5"
cb = [
    callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True),
    callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
]
#Entraînement de la tête seulement On n’entraîne que les couches ajoutées, pas EfficientNet
history1 = model.fit(train_gen, validation_data=val_gen, epochs=12, class_weight=class_weights, callbacks=cb)


# ====== FINE-TUNING ======

#On déverrouille EfficientNet, mais pas les premières couches ,permet à EfficientNet de s'adapter à votre dataset sans tout dérégler
base.trainable = True
for layer in base.layers[:200]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='categorical_crossentropy', metrics=['accuracy'])

ckpt_path_ft = "/kaggle/working/effnetb0_finetuned.h5"
cb2 = [
    callbacks.ModelCheckpoint(ckpt_path_ft, monitor='val_accuracy', save_best_only=True),
    callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
]

history2 = model.fit(train_gen, validation_data=val_gen, epochs=20, class_weight=class_weights, callbacks=cb2)


# ====== EVALUATION ======
model.load_weights(ckpt_path_ft)
loss, acc = model.evaluate(test_gen)
#Mesure la performance finale sur le test.
print(f"✅ Test accuracy: {acc:.4f}")
#Compare prédictions vs vrais labels.

y_pred = np.argmax(model.predict(test_gen), axis=1)
y_true = test_gen.classes
#Affiche précision / rappel / f1-score pour chaque maladie
labels = list(CLASS_INDICES.keys())
print(classification_report(y_true, y_pred, target_names=labels))
