import tensorflow as tf
import numpy as np
import h5py
import random
import os

from sionna.phy.ofdm import (
    ResourceGrid,
    ResourceGridMapper,
    LSChannelEstimator
)

from sionna.phy.mapping import (
    Mapper,
    Demapper
)

from sionna.phy.channel.tr38901 import TDL

from sionna.phy.channel import OFDMChannel



# =========================================================
# GPU MEMORY GROWTH
# =========================================================

gpus = tf.config.experimental.list_physical_devices('GPU')

if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)


# =========================================================
# RANDOM SEED
# =========================================================

SEED = 42

tf.random.set_seed(SEED)

np.random.seed(SEED)

random.seed(SEED)


# =========================================================
# SYSTEM PARAMETERS
# =========================================================

NUM_OFDM_SYMBOLS = 14

FFT_SIZE = 128

SUBCARRIER_SPACING = 15e3

CYCLIC_PREFIX_LENGTH = 16

NUM_TX = 2

NUM_RX = 2

NUM_STREAMS_PER_TX = 1

CARRIER_FREQUENCY = 3.5e9

SPEED_OF_LIGHT = 3e8


# =========================================================
# DATASET SPLIT
# =========================================================

TRAIN_SAMPLES = 50000

VAL_SAMPLES = 5000

TEST_SAMPLES = 5000

TOTAL_SAMPLES = (
    TRAIN_SAMPLES +
    VAL_SAMPLES +
    TEST_SAMPLES
)


# =========================================================
# SAVE DIRECTORY
# =========================================================

SAVE_DIR = "dataset"

os.makedirs(SAVE_DIR, exist_ok=True)

SAVE_FILE = os.path.join(
    SAVE_DIR,
    "cnn_transformer_ofdm_dataset.h5"
)


# =========================================================
# MODULATION SETTINGS
# =========================================================

MODULATION_CONFIG = {
    "QPSK": 2,
    "16QAM": 4,
    "64QAM": 6
}


# =========================================================
# CAM PARAMETERS
# =========================================================

snr_values = [-10, -5, 0, 5, 10, 15, 20, 25]

doppler_values = [200, 400, 600, 800, 1000]

delay_values = [50, 100, 150, 200, 250, 300]

channel_models = ["A", "B", "C"]


# =========================================================
# RESOURCE GRID
# =========================================================

resource_grid = ResourceGrid(

    num_ofdm_symbols=NUM_OFDM_SYMBOLS,

    fft_size=FFT_SIZE,

    subcarrier_spacing=SUBCARRIER_SPACING,

    num_tx=NUM_TX,

    num_streams_per_tx=NUM_STREAMS_PER_TX,

    cyclic_prefix_length=CYCLIC_PREFIX_LENGTH,

    pilot_pattern="kronecker",

    pilot_ofdm_symbol_indices=[2, 11]

)

print("\nRESOURCE GRID CREATED\n")


# =========================================================
# RESOURCE GRID MAPPER
# =========================================================

rg_mapper = ResourceGridMapper(

    resource_grid

)

print("RESOURCE GRID MAPPER CREATED\n")


# =========================================================
# LS ESTIMATOR
# =========================================================

ls_estimator = LSChannelEstimator(

    resource_grid=resource_grid,

    interpolation_type="nn"

)

print("LS ESTIMATOR CREATED\n")


# =========================================================
# IMPROVED LMMSE
# =========================================================

def improved_lmmse_estimation(

    h_ls,
    noise_variance

):

    h_ls_np = h_ls.numpy().astype(np.complex64)

    sigma2 = float(noise_variance.numpy())

    power = np.mean(
        np.abs(h_ls_np) ** 2
    )

    alpha = power / (
        power + sigma2 + 1e-8
    )

    h_lmmse = alpha * h_ls_np

    return h_lmmse.astype(np.complex64)


print("IMPROVED LMMSE READY\n")


# =========================================================
# COMPLEX -> REAL IMAG
# =========================================================

def complex_to_2channel(x):

    real = np.real(x)

    imag = np.imag(x)

    return np.stack(
        [real, imag],
        axis=-1
    ).astype(np.float32)


# =========================================================
# SIMPLE QAM DETECTOR
# =========================================================

def detect_symbols(

    received,
    estimated_channel

):

    equalized = received / (
        estimated_channel + 1e-8
    )

    return equalized.astype(np.complex64)


# =========================================================
# BER CALCULATION
# =========================================================

def calculate_ber(

    tx_symbols,
    detected_symbols

):

    tx_real = np.real(tx_symbols)

    det_real = np.real(detected_symbols)

    errors = np.sum(
        np.not_equal(
            np.sign(tx_real),
            np.sign(det_real)
        )
    )

    total = tx_real.size

    ber = errors / total

    return ber


# =========================================================
# CREATE HDF5 FILE
# =========================================================

h5_file = h5py.File(

    SAVE_FILE,

    "w"

)


# =========================================================
# CREATE DATASETS
# =========================================================

received_ds = h5_file.create_dataset(

    "received_signal",

    shape=(
        TOTAL_SAMPLES,
        1,
        NUM_RX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE,
        2
    ),

    dtype=np.float32

)

true_channel_ds = h5_file.create_dataset(

    "true_channel",

    shape=(
        TOTAL_SAMPLES,
        1,
        NUM_RX,
        NUM_TX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE,
        2
    ),

    dtype=np.float32

)

ls_estimate_ds = h5_file.create_dataset(

    "ls_estimate",

    shape=(
        TOTAL_SAMPLES,
        1,
        NUM_RX,
        NUM_TX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE,
        2
    ),

    dtype=np.float32

)

lmmse_estimate_ds = h5_file.create_dataset(

    "lmmse_estimate",

    shape=(
        TOTAL_SAMPLES,
        1,
        NUM_RX,
        NUM_TX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE,
        2
    ),

    dtype=np.float32

)

transmitted_ds = h5_file.create_dataset(

    "transmitted_symbols",

    shape=(
        TOTAL_SAMPLES,
        1,
        NUM_TX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE,
        2
    ),

    dtype=np.float32

)

detected_ds = h5_file.create_dataset(

    "detected_symbols",

    shape=(
        TOTAL_SAMPLES,
        1,
        NUM_RX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE,
        2
    ),

    dtype=np.float32

)

pilot_mask_ds = h5_file.create_dataset(

    "pilot_mask",

    shape=(
        TOTAL_SAMPLES,
        NUM_TX,
        1,
        NUM_OFDM_SYMBOLS,
        FFT_SIZE
    ),

    dtype=np.int8

)

pilot_symbols_ds = h5_file.create_dataset(

    "pilot_symbols",

    shape=(
        TOTAL_SAMPLES,
        NUM_TX,
        1,
        256,
        2
    ),

    dtype=np.float32

)

snr_ds = h5_file.create_dataset(

    "snr_db",

    shape=(TOTAL_SAMPLES,),

    dtype=np.float32

)

doppler_ds = h5_file.create_dataset(

    "doppler_hz",

    shape=(TOTAL_SAMPLES,),

    dtype=np.float32

)

delay_ds = h5_file.create_dataset(

    "delay_spread_ns",

    shape=(TOTAL_SAMPLES,),

    dtype=np.float32

)

channel_ds = h5_file.create_dataset(

    "channel_model",

    shape=(TOTAL_SAMPLES,),

    dtype="S1"

)

modulation_ds = h5_file.create_dataset(

    "modulation",

    shape=(TOTAL_SAMPLES,),

    dtype="S10"

)

ber_ds = h5_file.create_dataset(

    "ber",

    shape=(TOTAL_SAMPLES,),

    dtype=np.float32

)

split_ds = h5_file.create_dataset(

    "dataset_split",

    shape=(TOTAL_SAMPLES,),

    dtype="S10"

)


# =========================================================
# MAIN LOOP
# =========================================================

for sample in range(TOTAL_SAMPLES):

    print(
        f"\nGenerating Sample : "
        f"{sample+1}/{TOTAL_SAMPLES}"
    )


    # =====================================================
    # TRAIN / VAL / TEST SPLIT
    # =====================================================

    if sample < TRAIN_SAMPLES:

        split_type = "train"

    elif sample < (
        TRAIN_SAMPLES + VAL_SAMPLES
    ):

        split_type = "val"

    else:

        split_type = "test"


    # =====================================================
    # RANDOM MODULATION
    # =====================================================

    modulation_name = random.choice(

        list(MODULATION_CONFIG.keys())

    )

    BITS_PER_SYMBOL = MODULATION_CONFIG[
        modulation_name
    ]


    # =====================================================
    # MAPPER
    # =====================================================

    mapper = Mapper(

        "qam",

        BITS_PER_SYMBOL

    )


    # =====================================================
    # RANDOM CHANNEL CONDITIONS
    # =====================================================

    snr_db = random.choice(
        snr_values
    )

    doppler = random.choice(
        doppler_values
    )

    delay_spread = random.choice(
        delay_values
    )

    tdl_type = random.choice(
        channel_models
    )


    # =====================================================
    # SPEED
    # =====================================================

    speed = (

        doppler *
        SPEED_OF_LIGHT

    ) / CARRIER_FREQUENCY


    # =====================================================
    # TDL CHANNEL
    # =====================================================

    tdl_model = TDL(

        model=tdl_type,

        delay_spread=delay_spread * 1e-9,

        carrier_frequency=CARRIER_FREQUENCY,

        min_speed=speed,

        max_speed=speed

    )


    # =====================================================
    # OFDM CHANNEL
    # =====================================================

    ofdm_channel = OFDMChannel(

        channel_model=tdl_model,

        resource_grid=resource_grid,

        add_awgn=True,

        normalize_channel=True,

        return_channel=True

    )


    # =====================================================
    # NUMBER OF BITS
    # =====================================================

    num_data_symbols = (
        resource_grid.num_data_symbols
    )

    NUM_BITS = (

        num_data_symbols *
        BITS_PER_SYMBOL

    )


    # =====================================================
    # RANDOM BITS
    # =====================================================

    bits = tf.random.uniform(

        [

            1,
            NUM_TX,
            NUM_STREAMS_PER_TX,
            NUM_BITS

        ],

        minval=0,

        maxval=2,

        dtype=tf.int32

    )


    # =====================================================
    # QAM SYMBOLS
    # =====================================================

    qam_symbols = mapper(bits)


    # =====================================================
    # RESOURCE GRID
    # =====================================================

    x_rg = rg_mapper(
        qam_symbols
    )


    # =====================================================
    # NOISE VARIANCE
    # =====================================================

    noise_variance = tf.constant(

        10 ** (-snr_db / 10),

        dtype=tf.float32

    )


    # =====================================================
    # CHANNEL PASSING
    # =====================================================

    y, h = ofdm_channel(

        x_rg,

        noise_variance

    )


    # =====================================================
    # LS ESTIMATION
    # =====================================================

    h_ls, err_var = ls_estimator(

        y,

        noise_variance

    )


    # =====================================================
    # LMMSE
    # =====================================================

    h_lmmse = improved_lmmse_estimation(

        h_ls,

        noise_variance

    )


    # =====================================================
    # DETECTED SYMBOLS
    # =====================================================

    detected_symbols = detect_symbols(

        y.numpy(),

        h_lmmse

    )


    # =====================================================
    # BER
    # =====================================================

    ber = calculate_ber(

        x_rg.numpy(),

        detected_symbols

    )


    # =====================================================
    # PILOTS
    # =====================================================

    pilot_mask = (
        resource_grid
        .pilot_pattern
        .mask
        .numpy()
    )

    pilot_symbols = (
        resource_grid
        .pilot_pattern
        .pilots
        .numpy()
    )


    # =====================================================
    # SAVE
    # =====================================================

    received_ds[sample] = complex_to_2channel(
        y.numpy()
    )

    true_channel_ds[sample] = complex_to_2channel(
        h.numpy()
    )

    ls_estimate_ds[sample] = complex_to_2channel(
        h_ls.numpy()
    )

    lmmse_estimate_ds[sample] = complex_to_2channel(
        h_lmmse
    )

    transmitted_ds[sample] = complex_to_2channel(
        x_rg.numpy()
    )

    detected_ds[sample] = complex_to_2channel(
        detected_symbols
    )

    pilot_mask_ds[sample] = pilot_mask

    pilot_symbols_ds[sample] = complex_to_2channel(
        pilot_symbols
    )

    snr_ds[sample] = snr_db

    doppler_ds[sample] = doppler

    delay_ds[sample] = delay_spread

    channel_ds[sample] = tdl_type.encode()

    modulation_ds[sample] = modulation_name.encode()

    ber_ds[sample] = ber

    split_ds[sample] = split_type.encode()


# =========================================================
# CLOSE FILE
# =========================================================

h5_file.close()


# =========================================================
# COMPLETE
# =========================================================

print("\n================================================")

print("FULL DATASET GENERATED SUCCESSFULLY")

print("================================================\n")

print(f"Saved File : {SAVE_FILE}\n")

print("Dataset Includes:\n")

print("1. Received OFDM Signals")

print("2. True Channel")

print("3. LS Estimates")

print("4. LMMSE Estimates")

print("5. Transmitted Symbols")

print("6. Detected Symbols (X_hat)")

print("7. Pilot Masks")

print("8. Pilot Symbols")

print("9. BER")

print("10. SNR")

print("11. Doppler Shift")

print("12. Delay Spread")

print("13. TDL-A/B/C Channel Labels")

print("14. Train/Validation/Test Split")

print("15. Real + Imaginary Channel Representation\n")
