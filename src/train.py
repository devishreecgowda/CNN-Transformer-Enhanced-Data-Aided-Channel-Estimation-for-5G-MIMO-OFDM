# =========================================================
# FINAL COMPLETE ADAFORTITRAN-INSPIRED TRAINING + TESTING
# CNN + PATCH EMBEDDING + TRANSFORMER + CAM
# RE-ESTIMATION + ALL IMPORTANT GRAPHS
# =========================================================

import os
import h5py
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

from sklearn.metrics import mean_squared_error
from sklearn.manifold import TSNE

from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import *

# =========================================================
# GPU SETTINGS
# =========================================================

gpus = tf.config.experimental.list_physical_devices('GPU')

if gpus:

    for gpu in gpus:

        tf.config.experimental.set_memory_growth(
            gpu,
            True
        )

print("TensorFlow Version :", tf.__version__)
print("GPU Devices :", tf.config.list_physical_devices('GPU'))

# =========================================================
# CREATE FOLDERS
# =========================================================

os.makedirs("saved_models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)


# =========================================================
# DATASET PATH
# =========================================================

DATASET_PATH = "/kaggle/input/datasets/techeee/ofdm-dataset/cnn_transformer_ofdm_dataset.h5"

# =========================================================
# LOAD DATASET
# =========================================================

print("\nLOADING DATASET...\n")

h5_file = h5py.File(DATASET_PATH, "r")

received_signal = np.array(
    h5_file["received_signal"]
)

lmmse_estimate = np.array(
    h5_file["lmmse_estimate"]
)

true_channel = np.array(
    h5_file["true_channel"]
)

transmitted_symbols = np.array(
    h5_file["transmitted_symbols"]
)

snr_db = np.array(
    h5_file["snr_db"]
)

doppler_hz = np.array(
    h5_file["doppler_hz"]
)

delay_spread = np.array(
    h5_file["delay_spread_ns"]
)

dataset_split = np.array(
    h5_file["dataset_split"]
)

print("\nDATASET LOADED SUCCESSFULLY\n")

# =========================================================
# PREPROCESSING  Removes unnecessary dimensions.
# ================= ========================================

received_signal = np.squeeze(received_signal)

lmmse_estimate = np.squeeze(
    lmmse_estimate
)

true_channel = np.squeeze(
    true_channel
)

transmitted_symbols = np.squeeze(
    transmitted_symbols
)

print("Original Shapes")
print("Received :", received_signal.shape)
print("LMMSE :", lmmse_estimate.shape)
print("True Channel :", true_channel.shape)

# =========================================================
# REMOVE TX DIMENSION
# =========================================================

lmmse_estimate = np.mean(
    lmmse_estimate,
    axis=2
)

true_channel = np.mean(
    true_channel,
    axis=2
)

# =========================================================
# TRANSPOSE Reorders dimensions fro cnn 
# =========================================================

received_signal = np.transpose(
    received_signal,
    (0,2,3,1,4)
)

lmmse_estimate = np.transpose(
    lmmse_estimate,
    (0,2,3,1,4)
)

true_channel = np.transpose(
    true_channel,
    (0,2,3,1,4)
)

transmitted_symbols = np.transpose(
    transmitted_symbols,
    (0,2,3,1,4)
)

# =========================================================
# RESHAPE image 
# =========================================================

received_signal = received_signal.reshape(
    received_signal.shape[0],
    14,
    128,
    -1
)

lmmse_estimate = lmmse_estimate.reshape(
    lmmse_estimate.shape[0],
    14,
    128,
    -1
)

true_channel = true_channel.reshape(
    true_channel.shape[0],
    14,
    128,
    -1
)

transmitted_symbols = transmitted_symbols.reshape(
    transmitted_symbols.shape[0],
    14,
    128,
    -1
)

print("\nAfter Reshape")
print("Received :", received_signal.shape)
print("LMMSE :", lmmse_estimate.shape)
print("True Channel :", true_channel.shape)

received_signal = received_signal.astype(
    np.float32
)

lmmse_estimate = lmmse_estimate.astype(
    np.float32
)

true_channel = true_channel.astype(
    np.float32
)

transmitted_symbols = transmitted_symbols.astype(
    np.float32
)

# =========================================================
# NORMALIZATION
# =========================================================

received_signal = received_signal / (
    np.max(np.abs(received_signal)) + 1e-8
)

lmmse_estimate = lmmse_estimate / (
    np.max(np.abs(lmmse_estimate)) + 1e-8
)

true_channel = true_channel / (
    np.max(np.abs(true_channel)) + 1e-8
)

# =========================================================
# INPUT TENSOR  noisy signal
#classical estimation # 8 channels
# =========================================================

input_tensor = np.concatenate(
    [
        received_signal,
        lmmse_estimate
    ],
    axis=-1
)

print("\nInput Tensor Shape :", input_tensor.shape)

# =========================================================
# CHECK NaNs
# =========================================================

print("\nCHECKING NaNs\n")

print("Input Tensor :", np.isnan(input_tensor).sum())
print("True Channel :", np.isnan(true_channel).sum())
print("SNR :", np.isnan(snr_db).sum())
print("Doppler :", np.isnan(doppler_hz).sum())
print("Delay :", np.isnan(delay_spread).sum())

# =========================================================
# TRAIN / VAL / TEST
# =========================================================

train_indices = np.where(
    dataset_split == b"train"
)[0]

val_indices = np.where(
    dataset_split == b"val"
)[0]

test_indices = np.where(
    dataset_split == b"test"
)[0]

print("\nTRAIN :", len(train_indices))
print("VAL :", len(val_indices))
print("TEST :", len(test_indices))

# =========================================================
# POSITIONAL ENCODING positional information,patch ordering
# =========================================================

class PositionalEncoding(Layer):

    def __init__(
        self,
        sequence_length,
        embed_dim
    ):

        super(
            PositionalEncoding,
            self
        ).__init__()

        self.pos_embedding = self.add_weight(
            name="pos_embedding",
            shape=(
                1,
                sequence_length,
                embed_dim
            ),
            initializer="random_normal",
            trainable=True
        )

    def call(self, inputs):

        return inputs + self.pos_embedding

# =========================================================
# CAM BLOCK 
# =========================================================

def cam_block(

    snr_input,
    doppler_input,
    delay_input

):

    snr_feat = Dense(
        16,
        activation='relu'
    )(snr_input)

    doppler_feat = Dense(
        16,
        activation='relu'
    )(doppler_input)

    delay_feat = Dense(
        16,
        activation='relu'
    )(delay_input)

    cam = Concatenate()([

        snr_feat,
        doppler_feat,
        delay_feat

    ])

    cam = Dense(
        32,
        activation='relu'
    )(cam)

    return cam

# =========================================================
# TRANSFORMER BLOCK
# =========================================================

def transformer_block(

    x,
    num_heads=2,
    ff_dim=128

):

    attention_output = MultiHeadAttention(

        num_heads=num_heads,
        key_dim=32,
        dropout=0.1

    )(x, x)

    x1 = Add()([
        x,
        attention_output
    ])

    x1 = LayerNormalization()(x1)

    ff = Dense(
        ff_dim,
        activation='relu'
    )(x1)

    ff = Dropout(0.1)(ff)

    ff = Dense(
        x.shape[-1]
    )(ff)

    x2 = Add()([
        x1,
        ff
    ])

    x2 = LayerNormalization()(x2)

    return x2

# =========================================================
# BUILD MODEL
# =========================================================

def build_model():

    signal_input = Input(
        shape=(14,128,8),
        name='signal_input'
    )

    snr_input = Input(
        shape=(1,),
        name='snr_input'
    )

    doppler_input = Input(
        shape=(1,),
        name='doppler_input'
    )

    delay_input = Input(
        shape=(1,),
        name='delay_input'
    )

    # =====================================================
    # MULTI-SCALE CNN
    # =====================================================

    conv3 = Conv2D(
        32,
        (3,3),
        padding='same',
        activation='relu'
    )(signal_input)

    conv5 = Conv2D(
        32,
        (5,5),
        padding='same',
        activation='relu'
    )(signal_input)

    conv7 = Conv2D(
        32,
        (7,7),
        padding='same',
        activation='relu'
    )(signal_input)

    x = Concatenate()([
        conv3,
        conv5,
        conv7
    ])

    shallow = Conv2D(
        64,
        (3,3),
        padding='same',
        activation='relu'
    )(x)

     # =====================================================
    # PATCH EXTRACTION
    # =====================================================

    patches = Lambda(
        lambda z: tf.image.extract_patches(
            images=z,
            sizes=[1,3,2,1],
            strides=[1,3,2,1],
            rates=[1,1,1,1],
            padding='SAME'
        )
    )(shallow)


    patch_dim = patches.shape[-1]

    patch_h = patches.shape[1]
    patch_w = patches.shape[2]

    num_patches = patch_h * patch_w

    x = Reshape(
        (num_patches, patch_dim)
    )(patches)

    # =====================================================
    # PATCH EMBEDDING
    # =====================================================

    x = Dense(
        128,
        activation='relu'
    )(x)

    # =====================================================
    # CAM
    # =====================================================

    cam = cam_block(

        snr_input,
        doppler_input,
        delay_input

    )

    cam = Dense(
        128,
        activation='relu'
    )(cam)

    cam = RepeatVector(
        num_patches
    )(cam)

    x = Concatenate()([
        x,
        cam
    ])

    # =====================================================
    # FINAL EMBEDDING
    # =====================================================

    x = Dense(
        128,
        activation='relu'
    )(x)

    # =====================================================
    # POSITIONAL ENCODING
    # =====================================================

    x = PositionalEncoding(
        num_patches,
        128
    )(x)

    # =====================================================
    # TRANSFORMER
    # =====================================================

    x = transformer_block(x)
    x = transformer_block(x)
    x = transformer_block(x)

    # =====================================================
    # LATENT FEATURES
    # =====================================================

    latent_features = Dense(
        64,
        activation='relu',
        name='latent_features'
    )(x)

    # =====================================================
    # RECONSTRUCTION
    # =====================================================

    x = Dense(
        patch_dim,
        activation='relu'
    )(latent_features)

    x = Reshape(
        (
            patch_h,
            patch_w,
            patch_dim
        )
    )(x)

    x = UpSampling2D(
        size=(3,2)
    )(x)
    
    x = Conv2D(
        64,
        (3,3),
        padding='same',
        activation='relu'
    )(x)
    
    x = Cropping2D(
        cropping=((0,1),(0,0))
    )(x)

    # =====================================================
    # RESIDUAL FUSION
    # =====================================================

    x = Add()([
        x,
        shallow
    ])

    # =====================================================
    # CHANNEL OUTPUT
    # =====================================================

    channel_output = Conv2D(

        4,

        (1,1),

        padding='same',

        activation='linear',

        name='channel_output'

    )(x)

    # =====================================================
    # CLASSIFIER
    # =====================================================

    classifier = GlobalAveragePooling1D()(
        latent_features
    )

    classifier = Dense(
        64,
        activation='relu'
    )(classifier)

    classifier = Dropout(0.3)(classifier)

    classifier_output = Dense(
        1,
        activation='sigmoid',
        name='classifier_output'
    )(classifier)

    # =====================================================
    # MODEL
    # =====================================================

    model = Model(

        inputs=[

            signal_input,
            snr_input,
            doppler_input,
            delay_input

        ],

        outputs=[

            channel_output,
            classifier_output

        ]

    )

    # =====================================================
    # COMPILE
    # =====================================================

    model.compile(

        optimizer=tf.keras.optimizers.Adam(

            learning_rate=1e-5,

            clipnorm=1.0

        ),

        loss={

            "channel_output":"mse",

            "classifier_output":"binary_crossentropy"

        },

        metrics={

            "channel_output":["mse"],

            "classifier_output":["accuracy"]

        }

    )

    return model

# =========================================================
# BUILD MODEL
# =========================================================

model = build_model()

model.summary()

# =========================================================
# CALLBACKS
# =========================================================

checkpoint = ModelCheckpoint(

    "saved_models/best_model.keras",

    monitor="val_loss",

    save_best_only=True,

    verbose=1

)

earlystop = EarlyStopping(

    monitor='val_loss',

    patience=10,

    restore_best_weights=True

)

reduce_lr = ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.5,

    patience=3,

    min_lr=1e-7

)

# =========================================================
# DATA GENERATOR
# =========================================================

def data_generator(
    indices,
    batch_size=8
):

    while True:

        np.random.shuffle(indices)

        for start in range(
            0,
            len(indices),
            batch_size
        ):

            end = start + batch_size

            batch_idx = np.sort(
                indices[start:end]
            )

            received_batch = received_signal[
                batch_idx
            ]

            lmmse_batch = lmmse_estimate[
                batch_idx
            ]

            true_batch = true_channel[
                batch_idx
            ]

            snr_batch = snr_db[
                batch_idx
            ].reshape(-1,1).astype(np.float32)

            doppler_batch = doppler_hz[
                batch_idx
            ].reshape(-1,1).astype(np.float32)

            delay_batch = delay_spread[
                batch_idx
            ].reshape(-1,1).astype(np.float32)

            input_batch = np.concatenate(
                [
                    received_batch,
                    lmmse_batch
                ],
                axis=-1
            )

            classifier_batch = (
                (
                    snr_batch >= 10
                ) &
                (
                    doppler_batch <= 600
                )
            ).astype(np.float32)

            yield (

                (

                    input_batch,
                    snr_batch,
                    doppler_batch,
                    delay_batch

                ),

                {

                    "channel_output":true_batch,

                    "classifier_output":classifier_batch

                }

            )

# =========================================================
# GENERATORS
# =========================================================

batch_size = 8

train_generator = data_generator(
    train_indices,
    batch_size
)

val_generator = data_generator(
    val_indices,
    batch_size
)

# =========================================================
# TRAIN MODEL
# =========================================================

history = model.fit(

    train_generator,

    validation_data=val_generator,

    steps_per_epoch=len(train_indices)//batch_size,

    validation_steps=len(val_indices)//batch_size,

    epochs=50,

    callbacks=[

        checkpoint,
        earlystop,
        reduce_lr

    ],

    verbose=1

)

# =========================================================
# SAVE MODEL
# =========================================================

model.save(
    "saved_models/final_model.keras"
)

print("\nMODEL SAVED SUCCESSFULLY\n")
# =========================================================
# TRAINING LOSS GRAPH
# =========================================================

plt.figure(figsize=(8,6))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    "graphs/training_loss_curve.png"
)

plt.close()

# =========================================================
# CLASSIFIER ACCURACY GRAPH
# =========================================================

plt.figure(figsize=(8,6))

plt.plot(
    history.history['classifier_output_accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_classifier_output_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Classifier Accuracy Curve")

plt.legend()
plt.grid(True)

plt.savefig(
    "graphs/classifier_accuracy_curve.png"
)

plt.close()

print("\nTRAINING GRAPHS SAVED SUCCESSFULLY\n")
