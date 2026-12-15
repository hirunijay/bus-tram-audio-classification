"""
COMP.SGN.120 Binary calassification of vehicle sounds
By: Hiruni Jayasinghe, Kerttu Henttonen
Student IDs: ,152932327

Program consists model that aims to classify audio samples into two
classes (bus and tram), and also all the preparation needed to the audio
samples before the SMV model.
"""

from pathlib import Path
import imageio_ffmpeg
import subprocess
import shutil
import soundfile as sf
import numpy as np
import librosa
import mahplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

#Converting the audio samples to .wav

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

audio_extensions = [".m4a", ".mp3", ".wav"]

for category in ["bus", "tram"]:

    input_folder = Path("../data/raw") / category
    output_folder = Path("../data/converted") / category

    output_folder.mkdir(parents=True, exist_ok=True)

    for file in input_folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in audio_extensions:
            continue

        output_file = output_folder / (file.stem + ".wav")

        if output_file.exists():
            print(f"Already exists, skipping: {file.name}")
            continue

        # Copy existing WAV files
        if file.suffix.lower() == ".wav":
            shutil.copy2(file, output_file)
            print(f"Copied WAV: {file.name}")

        # Convert M4A and MP3 files
        else:
            subprocess.run([
                ffmpeg,
                "-i", str(file),
                "-y",
                str(output_file)
            ], check=True)

            print(f"Converted: {file.name}")

print("\nAll recordings processed!")

#Trimming the samples to right length

processed_path = Path("../data/converted")

for category in ["bus", "tram"]:
    folder = processed_path / category

    for file in folder.glob("*.wav"):
        audio, sr = sf.read(file)

        duration = len(audio) / sr

        if duration > 6:
            # Calculate the starting sample for the last 6 seconds
            start_sample = len(audio) - (6 * sr)

            # Keep only the last 6 seconds
            trimmed_audio = audio[start_sample:]

            # Overwrite the existing WAV file
            sf.write(file, trimmed_audio, sr)

            print(f"Trimmed {file.name}: {duration:.2f}s -> 6.00s")

        else:
            print(f"Skipped {file.name}: {duration:.2f}s")

print("Trimming completed!")

#Normalizing all the samples with their own max value

input_path = Path("../data/converted")
output_path = Path("../data/normalized")

for category in ["bus", "tram"]:
    input_folder = input_path / category
    output_folder = output_path / category

    output_folder.mkdir(parents=True, exist_ok=True)

    for file in input_folder.glob("*.wav"):
        audio, sr = sf.read(file)

        # Find the maximum absolute amplitude
        peak = np.max(np.abs(audio))

        # Apply peak normalization
        if peak > 0:
            normalized_audio = audio / peak
        else:
            normalized_audio = audio

        # Save normalized audio
        output_file = output_folder / file.name
        sf.write(output_file, normalized_audio, sr)

        print(f"Normalized: {file.name}")

print("Normalization completed!")

# check for original maximum amplitude and amplitude after normalization
for category in ["bus", "tram"]:
    for file in (Path("../data/converted") / category).glob("*.wav"):

        original, sr = sf.read(file)
        normalized, _ = sf.read(
            Path("../data/normalized") / category / file.name
        )

        print(
            file.name,
            "Original maximum amplitude:", round(np.max(np.abs(original)), 4),
            "Normalized maximum amplitude:", round(np.max(np.abs(normalized)), 4)
        )

#Plotting figure for example purposes to the report

original, sr_o = librosa.load("../data/converted/tram/Ratikka12.wav")
normalized, sr_n = librosa.load("../data/normalized/tram/Ratikka12.wav")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(original, color="orange")
plt.title("Original Audio")
plt.xlabel("Sampling points")
plt.ylabel("Amplitude")
plt.ylim(-1, 1)

plt.subplot(1, 2, 2)
plt.plot(normalized, color="blue")
plt.title("Normalized Audio")
plt.xlabel("Sampling points")
plt.ylabel("Amplitude")
plt.ylim(-1, 1)

plt.tight_layout()
plt.show()

# shows details of each recording in the dataset

data_path = Path("../data/converted")

recordings = []

for category in ["bus", "tram"]:
    folder = data_path / category

    for file in folder.glob("*.wav"):
        info = sf.info(file)

        recordings.append({
            "filename": file.name,
            "class": category,
            "duration": round(info.duration, 2),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "format": info.format
        })

df = pd.DataFrame(recordings)

display(df)

# displays the details of the dataset
print("Total recordings:", len(df))

print("\nRecordings per class:")
print(df["class"].value_counts())

print("\nDuration statistics:")
print(df.groupby("class")["duration"].describe())

print("\nSample rates:")
print(df["sample_rate"].value_counts())

print("\nNumber of channels:")
print(df["channels"].value_counts())

#Figure plotting function
def plot_figure(sample_1, sample_2, title_1, title_2, x_label, y_label):
    """
    Plots figure with two subplots.

    :param sample_1: First sample (bus)
    :param sample_2: Second sample (tram)
    :param title_1: title of the first sample
    :param title_2: title of the second sample
    :param x_label: x-axis label
    :param y_label: y-axis label
    """

    ymax = max(np.max(sample_1), np.max(sample_2))

    #Time axes
    times_1 = librosa.times_like(sample_1, sr=22050, hop_length=512)
    times_2 = librosa.times_like(sample_2, sr=22050, hop_length=512)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.ylim(ymax=ymax)
    plt.plot(times_1, sample_1)
    plt.title(title_1)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    plt.subplot(1, 2, 2)
    plt.ylim(ymax=ymax)
    plt.plot(times_2, sample_2)
    plt.title(title_2)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    plt.tight_layout()
    plt.show()

#Spectrogram plotting function
def plot_spectrogram(sample_1, sample_2, title_1, title_2, x_label, y_label):
    """
    Plots spectrogram figure with two subplots.

    :param sample_1: first sample (bus)
    :param sample_2: second sample (tram)
    :param title_1: title of the first sample
    :param title_2: title of the second sample
    :param x_label: x-axis label
    :param y_label: y-axis label
    """

    vmin = min(np.min(sample_1), np.min(sample_2))
    vmax = max(np.max(sample_1), np.max(sample_2))

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    librosa.display.specshow(sample_1, sr=22050, x_axis="time", cmap="viridis",
               vmin=vmin, vmax=vmax)
    plt.title(title_1)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    plt.subplot(1, 2, 2)
    librosa.display.specshow(sample_2, sr=22050, x_axis="time", cmap="viridis",
               vmin=vmin, vmax=vmax)
    plt.title(title_2)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    plt.colorbar()
    plt.tight_layout()
    plt.show()
#%%
#Comparing different features by plotting example audiofiles

bus_exmpl, sr_1 = librosa.load("../data/normalized/bus/Bussi6.wav", sr=None)
tram_exmpl, sr_2 = librosa.load("../data/normalized/tram/Ratikka4.wav", sr=None)

#MFCC
bus_mfcc = librosa.feature.mfcc(y=bus_exmpl, sr=sr_1, n_mfcc=13)
tram_mfcc = librosa.feature.mfcc(y=tram_exmpl, sr=sr_2, n_mfcc=13)

plot_spectrogram(bus_mfcc, tram_mfcc, "Bus MFCC", "Tram MFCC", "Time", "MFCC coefficient")

#Zero crossing rate
bus_zcr = librosa.feature.zero_crossing_rate(bus_exmpl)[0]
tram_zcr = librosa.feature.zero_crossing_rate(tram_exmpl)[0]

plot_figure(bus_zcr, tram_zcr, "Bus ZCR", "Tram ZCR", "Time", "Zero crossing rate")

#RMS
bus_rms = librosa.feature.rms(y=bus_exmpl)[0]
tram_rms = librosa.feature.rms(y=tram_exmpl)[0]

plot_figure(bus_rms, tram_rms, "Bus RMS", "Tram RMS", "Time", "RMS energy")

#Spectral centroid
bus_centroid = librosa.feature.spectral_centroid(y=bus_exmpl)[0]
tram_centroid = librosa.feature.spectral_centroid(y=tram_exmpl)[0]

plot_figure(bus_centroid, tram_centroid, "Bus", "Tram", "Time", "Spectral centroid")

#Spectral rollof
bus_rolloff = librosa.feature.spectral_rolloff(y=bus_exmpl,sr=22050)[0]
tram_rolloff = librosa.feature.spectral_rolloff(y=tram_exmpl,sr=22050)[0]

plot_figure(bus_rolloff, tram_rolloff, "Bus", "Tram", "Time", "Spectral rolloff")

#Spectral bandwidth
bus_bandwidth = librosa.feature.spectral_bandwidth(y=bus_exmpl,sr=22050)[0]
tram_bandwidth = librosa.feature.spectral_bandwidth(y=tram_exmpl,sr=22050)[0]

plot_figure(bus_bandwidth, tram_bandwidth, "Bus", "Tram", "Time", "Spectral bandwidth")

#Feature extraction function

def extract_features(data_file):
    """
    Extracts features from a wav file and saves them into a numpy array

    :param data_file: file path, the audio file path
    :return: array, array including the extracted features
    """

    # Load audio and resample to 22050 Hz
    audio, sr = librosa.load(data_file, sr=22050, mono=True)
    features = []

    # MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    features.append(np.mean(centroid))
    features.append(np.std(centroid))

    # Spectral rolloff
    rollof = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    features.append(np.mean(rollof))
    features.append(np.std(rollof))

    # Zero crossing rate
    zero_crossing = librosa.feature.zero_crossing_rate(audio)
    features.append(np.mean(zero_crossing))
    features.append(np.std(zero_crossing))

    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    features.append(np.mean(bandwidth))
    features.append(np.std(bandwidth))

    return np.array(features)

# extract features from all normalized recordings

data_path = Path("../data/normalized")

all_features = []

for category in ["bus", "tram"]:

    folder = data_path / category

    for file in folder.glob("*.wav"):

        features = extract_features(file)

        row = {
            "filename": file.name,
            "label": category
        }

        for i, value in enumerate(features):
            row[f"feature_{i+1}"] = value

        all_features.append(row)

df_features = pd.DataFrame(all_features)

print("Dataset shape:", df_features.shape)

display(df_features.head())

#Adding recorder username information to the samples
def get_username(filename):
    name = Path(filename).stem
    parts = name.split("__")

    # Freesound filename
    if len(parts) >= 3:
        return parts[1]

    # my data (English naming)
    if name.lower().startswith(("bus", "tram")):
        return "hirunij"

    # kerttu's data (Finnish naming)
    if name.lower().startswith(("bussi", "ratikka")):
        return "kertssh"

    return "unknown"

# Add username column
df_features["username"] = df_features["filename"].apply(get_username)

# Reorder columns: filename, label, username, then features
columns = ["filename", "label", "username"] + [
    col for col in df_features.columns
    if col not in ["filename", "label", "username"]
]

df_features = df_features[columns]
#%%
# save the extracted features in to a csv
df_features.to_csv(
    "../data/audio_features.csv",
    index=False
)

# Load the extracted features
df = pd.read_csv("../data/audio_features.csv")

print("Dataset shape:", df.shape)
display(df.head())

# Identify the 34 extracted feature columns
feature_columns = [
    col for col in df.columns if col.startswith("feature_")
]

print("Number of features:", len(feature_columns))

test_user = "hirunij"
validation_user = "lclcll123"

test_df = df[df["username"] == test_user].copy()

validation_df = df[
    df["username"] == validation_user
].copy()

train_df = df[
    ~df["username"].isin([test_user, validation_user])
].copy()

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_val = validation_df[feature_columns]
y_val = validation_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)


# Create the SVM classifier
model = SVC(kernel="rbf", C=1.0, random_state=42)

# Train the model
model.fit(X_train_scaled, y_train)

print("SVM model training completed!")

# Predict validation labels
y_val_pred = model.predict(X_val_scaled)

# Accuracy
print("Validation accuracy:",
      accuracy_score(y_val, y_val_pred))

# Precision, recall and F1-score
print("\nClassification report:")
print(classification_report(y_val, y_val_pred))

# Confusion matrix
cm = confusion_matrix(y_val, y_val_pred, labels=["bus", "tram"])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bus", "Tram"]
)

disp.plot()
plt.title("SVM - Validation Confusion Matrix")
plt.show()


# train the knn model
knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train_scaled, y_train)

# Predict validation labels
y_val_pred_knn = knn_model.predict(X_val_scaled)

print("KNN validation accuracy:",
      accuracy_score(y_val, y_val_pred_knn))
#%%
# train the logistic regresion model
logreg_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logreg_model.fit(X_train_scaled, y_train)

# Predict validation labels
y_val_pred_logreg = logreg_model.predict(X_val_scaled)

print("Logistic Regression validation accuracy:",
      accuracy_score(y_val, y_val_pred_logreg))
#%%
# compare all 3 models

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Predictions from all three models
predictions = {
    "SVM": model.predict(X_val_scaled),
    "KNN": y_val_pred_knn,
    "Logistic Regression": y_val_pred_logreg
}

# Collect evaluation results
results = []

for model_name, y_pred in predictions.items():

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, average="macro", zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, average="macro", zero_division=0
        ),
        "F1-score": f1_score(
            y_val, y_pred, average="macro", zero_division=0
        )
    })

# Display comparison
results_df = pd.DataFrame(results)

display(results_df.round(3))
#%%
import matplotlib.pyplot as plt

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-score"]
].plot(kind="bar", figsize=(10, 5))

plt.title("Comparison of Classification Models")
plt.ylabel("Score")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# confusion matrices

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (model_name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_val, y_pred, labels=["bus", "tram"])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Bus", "Tram"]
    )

    disp.plot(ax=ax, colorbar=False)
    ax.set_title(model_name)

plt.tight_layout()
plt.show()

# Check the number of bus and tram recordings in each dataset

print("Training dataset:")
print(train_df["label"].value_counts())

print("\nValidation dataset:")
print(validation_df["label"].value_counts())

print("\nTest dataset:")
print(test_df["label"].value_counts())


# Check which users contributed recordings to each dataset

print("\nTraining users:", train_df["username"].unique())
print("Validation users:", validation_df["username"].unique())
print("Test users:", test_df["username"].unique())

#Since all the models give the same identical validation results,
# SVM model is selected as it is considered a suitable model for
# classification using extracted audio features.

# Use the trained SVM model to predict the labels of the test recordings
y_test_pred = model.predict(X_test_scaled)


# Calculate the accuracy of the model on the test dataset
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))


# Display precision, recall and F1-score for each class
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# Calculate the confusion matrix by comparing actual and predicted labels
cm = confusion_matrix(y_test, y_test_pred, labels=["bus", "tram"])


# Display the confusion matrix with readable class names
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bus", "Tram"]
)

# Plot the confusion matrix
disp.plot(cmap="Blues")

plt.title("SVM - Test Confusion Matrix")
plt.show()

# Create a DataFrame containing the actual and predicted labels
test_results = test_df[["filename", "username", "label"]].copy()

# Add the labels predicted by the SVM model
test_results["predicted_label"] = y_test_pred

# Identify recordings where the actual and predicted labels do not match
misclassified = test_results[
    test_results["label"] != test_results["predicted_label"]
]

# Display the misclassified recordings
print("Number of misclassified recordings:", len(misclassified))
display(misclassified)

# Save the actual and predicted labels for each test recording

test_results.to_csv(
    "../data/svm_test_predictions.csv",
    index=False
)

print("Test predictions saved successfully.")