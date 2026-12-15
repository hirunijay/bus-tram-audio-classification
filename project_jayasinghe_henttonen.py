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
