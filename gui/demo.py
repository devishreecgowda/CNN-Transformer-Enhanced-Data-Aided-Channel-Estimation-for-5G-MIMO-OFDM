# =========================================================
# OFDM VALIDATION TESTING GUI
# CLEAN UPDATED VERSION
# LOADS ONLY VALIDATION DATA
# LOADS ONLY WEIGHTS
# PROFESSIONAL LINE GRAPHS
# =========================================================

import tkinter as tk
from tkinter import ttk
from tkinter import messagebox

import numpy as np
import tensorflow as tf
import h5py
import matplotlib.pyplot as plt

from tensorflow.keras.layers import *
from tensorflow.keras.models import Model

# =========================================================
# MODEL PATH
# =========================================================

MODEL_PATH = "best_model.keras"

# =========================================================
# DATASET PATH
# =========================================================

DATASET_PATH = "cnn_transformer_ofdm_dataset.h5"

# =========================================================
# LOAD ONLY VALIDATION DATA
# =========================================================

print("\nLOADING VALIDATION DATA ONLY...\n")

h5_file = h5py.File(
    DATASET_PATH,
    "r"
)

dataset_split = np.array(
    h5_file["dataset_split"]
)

val_indices = np.where(
    dataset_split == b"val"
)[0]

print(
    "\nVALIDATION SAMPLES :",
    len(val_indices)
)

received_signal = h5_file[
    "received_signal"
][val_indices]

lmmse_estimate = h5_file[
    "lmmse_estimate"
][val_indices]

true_channel = h5_file[
    "true_channel"
][val_indices]

snr_db = h5_file[
    "snr_db"
][val_indices]

doppler_hz = h5_file[
    "doppler_hz"
][val_indices]

delay_spread = h5_file[
    "delay_spread_ns"
][val_indices]

print(
    "\nONLY VALIDATION DATA LOADED SUCCESSFULLY"
)

# =========================================================
# PREPROCESSING
# =========================================================

received_signal = np.squeeze(
    received_signal
)

lmmse_estimate = np.squeeze(
    lmmse_estimate
)

true_channel = np.squeeze(
    true_channel
)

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
# TRANSPOSE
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

# =========================================================
# RESHAPE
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

# =========================================================
# FLOAT32
# =========================================================

received_signal = received_signal.astype(
    np.float32
)

lmmse_estimate = lmmse_estimate.astype(
    np.float32
)

true_channel = true_channel.astype(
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
# POSITIONAL ENCODING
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

print("\nBUILDING MODEL...\n")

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

# =========================================================
# MULTI SCALE CNN
# =========================================================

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

# =========================================================
# PATCH EXTRACTION
# =========================================================

patches = Lambda(

    lambda z: tf.image.extract_patches(

        images=z,

        sizes=[1,3,2,1],

        strides=[1,3,2,1],

        rates=[1,1,1,1],

        padding='SAME'

    ),

    output_shape=(5,64,384)

)(shallow)

patch_dim = 384

patch_h = 5
patch_w = 64

num_patches = patch_h * patch_w

# =========================================================
# RESHAPE
# =========================================================

x = Reshape(
    (num_patches, patch_dim)
)(patches)

# =========================================================
# PATCH EMBEDDING
# =========================================================

x = Dense(
    128,
    activation='relu'
)(x)

# =========================================================
# CAM
# =========================================================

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

# =========================================================
# FINAL EMBEDDING
# =========================================================

x = Dense(
    128,
    activation='relu'
)(x)

# =========================================================
# POSITIONAL ENCODING
# =========================================================

x = PositionalEncoding(
    num_patches,
    128
)(x)

# =========================================================
# TRANSFORMER
# =========================================================

x = transformer_block(x)
x = transformer_block(x)
x = transformer_block(x)

# =========================================================
# LATENT FEATURES
# =========================================================

latent_features = Dense(
    64,
    activation='relu',
    name='latent_features'
)(x)

# =========================================================
# RECONSTRUCTION
# =========================================================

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

# =========================================================
# RESIDUAL CONNECTION
# =========================================================

x = Add()([
    x,
    shallow
])

# =========================================================
# OUTPUT
# =========================================================

channel_output = Conv2D(

    4,

    (1,1),

    padding='same',

    activation='linear',

    name='channel_output'

)(x)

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

# =========================================================
# FINAL MODEL
# =========================================================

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

# =========================================================
# LOAD WEIGHTS
# =========================================================

print("\nLOADING MODEL WEIGHTS...\n")

model.load_weights(
    MODEL_PATH
)

print(
    "\nWEIGHTS LOADED SUCCESSFULLY"
)

# =========================================================
# RUN PREDICTION
# =========================================================

def run_prediction():

    try:

        selected_row = int(
            row_var.get()
        )

        actual_index = selected_row

        received = received_signal[
            actual_index
        ]

        lmmse = lmmse_estimate[
            actual_index
        ]

        true = true_channel[
            actual_index
        ]

        snr = np.array([
            snr_db[actual_index]
        ]).reshape(-1,1)

        doppler = np.array([
            doppler_hz[actual_index]
        ]).reshape(-1,1)

        delay = np.array([
            delay_spread[actual_index]
        ]).reshape(-1,1)

        # =================================================
        # INPUT
        # =================================================

        input_tensor = np.concatenate(
            [
                received,
                lmmse
            ],
            axis=-1
        )

        input_tensor = np.expand_dims(
            input_tensor,
            axis=0
        )

        # =================================================
        # PREDICTION
        # =================================================

        pred_channel, pred_classifier = model.predict(

            [
                input_tensor,
                snr,
                doppler,
                delay
            ],

            verbose=0
        )

        pred_channel = pred_channel[0]

        # =================================================
        # METRICS
        # =================================================

        mse = np.mean(
            (pred_channel - true) ** 2
        )

        mae = np.mean(
            np.abs(pred_channel - true)
        )

        # =================================================
        # CHANNEL STATUS
        # =================================================

        classifier_score = pred_classifier[0][0]

        if classifier_score >= 0.5:

            channel_status = "GOOD CHANNEL"

        else:

            channel_status = "BAD CHANNEL"

        # =================================================
        # UPDATE TEXT
        # =================================================

        output_text.delete(
            "1.0",
            tk.END
        )

        output_text.insert(

            tk.END,

f"""
==================================================

VALIDATION SAMPLE RESULT

==================================================

VALIDATION ROW :
{selected_row}

SNR :
{snr[0][0]:.2f}

DOPPLER :
{doppler[0][0]:.2f}

DELAY SPREAD :
{delay[0][0]:.2f}

CLASSIFIER SCORE :
{classifier_score:.6f}

CHANNEL STATUS :
{channel_status}

MSE ERROR :
{mse:.10f}

MAE ERROR :
{mae:.10f}

==================================================
"""
        )

      

        # =================================================
        # ERROR CURVE
        # =================================================

        error_curve = np.abs(
            pred_channel[0,:,0] -
            true[0,:,0]
        )

        plt.figure(figsize=(14,5))

        plt.plot(
            error_curve,
            linewidth=2
        )

        plt.title(
            "Prediction Error Curve"
        )

        plt.xlabel("Subcarrier Index")

        plt.ylabel("Absolute Error")

        plt.grid(True)

        plt.tight_layout()

        plt.show()

        # =================================================
        # RECEIVED SIGNAL
        # =================================================

        plt.figure(figsize=(14,5))

        plt.plot(
            received[0,:,0],
            linewidth=2
        )

        plt.title(
            "Received Signal"
        )

        plt.xlabel("Subcarrier Index")

        plt.ylabel("Amplitude")

        plt.grid(True)

        plt.tight_layout()

        plt.show()

    except Exception as e:

        messagebox.showerror(
            "ERROR",
            str(e)
        )

# =========================================================
# TKINTER GUI
# =========================================================

root = tk.Tk()

root.title(
    "OFDM VALIDATION TESTING GUI"
)

root.geometry("800x650")

root.configure(
    bg="#EAF2F8"
)

# =========================================================
# TITLE
# =========================================================

title = tk.Label(

    root,

    text="OFDM VALIDATION TESTING SYSTEM",

    font=("Arial",20,"bold"),

    bg="#EAF2F8",

    fg="darkblue"

)

title.pack(
    pady=15
)

# =========================================================
# MAIN FRAME
# =========================================================

frame = tk.Frame(

    root,

    bg="white",

    bd=3,

    relief="ridge"

)

frame.pack(

    padx=20,

    pady=10,

    fill="both",

    expand=True

)

# =========================================================
# ROW LABEL
# =========================================================

label = tk.Label(

    frame,

    text="Select Validation Row",

    font=("Arial",14,"bold"),

    bg="white"

)

label.pack(
    pady=15
)

# =========================================================
# COMBOBOX
# =========================================================

row_var = tk.StringVar()

combo = ttk.Combobox(

    frame,

    textvariable=row_var,

    width=35,

    font=("Arial",12)

)

combo['values'] = list(
    range(len(received_signal))
)

combo.current(0)

combo.pack(
    pady=10
)

# =========================================================
# BUTTON
# =========================================================

button = tk.Button(

    frame,

    text="RUN VALIDATION PREDICTION",

    font=("Arial",14,"bold"),

    bg="green",

    fg="white",

    width=30,

    height=2,

    command=run_prediction

)

button.pack(
    pady=20
)

# =========================================================
# OUTPUT TEXT
# =========================================================

output_text = tk.Text(

    frame,

    width=90,

    height=18,

    font=("Consolas",11),

    bd=2,

    relief="solid"

)

output_text.pack(
    pady=10
)

# =========================================================
# RUN GUI
# =========================================================

root.mainloop()
