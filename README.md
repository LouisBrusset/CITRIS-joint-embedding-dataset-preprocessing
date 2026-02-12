# CITRIS ATC Voice2Trajectory joint embedding (dataset preprocessing)

This repository is a useful tool that takes Audio ATC communication and ADS-B structured data points and preprocess them to be used as training data of a joint embedding Voice2Structured architecture.

Inputs are ATC communication audio files and ADS-B structured data points (latitude, longitude, altitude, speed, heading, etc.) synchronized in time that have been recorded thanks to this other repository: [CITRIS-llm-for-atc-dataset](https://github.com/LouisBrusset/CITRIS-llm-for-atc-dataset/tree/main)

Outputs are preprocessed Audio waveforms and corresponding structured data points tensors ready to be used as training data for a joint embedding architecture.

This dataset will be useful in the long term work about vision language models (VLMs) for ATC applications as part of the [CITRIS](https://citris-uc.org/) Lab at UC Berkeley.



## Table of Contents

1. [Table of Contents](#-table-of-contents)
2. [Installation](#-installation)
3. [Users Guide](#-users-guide)
4. [How does it work?](#-how-does-it-work)
5. [How to stop it?](#-how-to-stop-it)
6. [File Structure](#-file-structure)
7  [Particularly: Audio demultiplexing](#-particularly-audio-demultiplexing)
   - [Prerequisites](#-prerequisites)
   - [Installation & Setup](#-installation--setup)
   - [Record Different Frequencies](#-record-different-frequencies)
   - ["FileNotFoundError" related to FFmpeg](#-filenotfounderror-related-to-ffmpeg)
   - [Notes](#-notes)
9. [Particularly: Audio transcription](#-particularly-audio-transcription)
10. [Particularly: ADS-B filtering](#-particularly-ads-b-filtering)
11. [Particularly: Grammar Analysis](#-particularly-grammar-analysis)


## Installation

This section is focused on the audio transcription pipeline and its dependencies.

1. Clone the repository:

```bash
git clone https://github.com/LouisBrusset/CITRIS-joint-embedding-dataset-preprocessing.git
cd CITRIS-joint-embedding-dataset-preprocessing
```

2. Install Visual Studio Tools 2026 (Windows, required for some audio/ML packages):

- Download Visual Studio Build Tools: [https://visualstudio.microsoft.com/visual-cpp-build-tools/](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
- Run the installer, select the "Desktop development with C++" workload.
- In the workload details, ensure these two options are checked:
   - MSVC v142/v143 (Visual C++ 14.x build tools)
   - Windows 10/11 SDK
- Install the selected components (large download)
- Then, restart Windows.

3. Create and activate a virtual environment (recommended):

```powershell
# Using venv
python -m venv .venv
.venv\Scripts\Activate.ps1   # PowerShell

# Or, if you prefer uv (pipx/uv):
python -m pip install --user pipx; python -m pipx ensurepath
pipx install uv
uv venv --python 3.12
```

4. Install project dependencies (transcription pipeline):

```bash
uv pip install -e .
```

5. If you get a `ModuleNotFoundError: No module named 'pkg_resources'`:

```powershell
# Ensure pip exists in the venv
python -m ensurepip --upgrade

# Reinstall setuptools to restore pkg_resources
python -m pip install -U "setuptools<70"
```

Note: the project uses `pyproject.toml` for dependency configuration.


## Users Guide

### Run the collectors
- All entry scripts are in the `scripts/` folder. The main orchestrator is `scripts/main.py` and runs METAR, ADS-B, and audio collectors together.
- From the repository root, after activating your virtual environment, run:

```bash
cd CITRIS-llm-for-atc-dataset
source .venv/bin/activate   # Linux/Mac/Bash
.venv\Scripts\Activate.ps1  # Windows PowerShell
.venv\Scripts\activate      # Windows CMD
```

```bash
cd scripts
uv run main.py
```

- The launcher asks whether to delete existing data in `results/parallel_recording` before starting.
- You can run other helpers in `scripts/` the same way: `uv run scripts/<script_directory>/<other_script>.py`.



## How does it work?
The main script `scripts/main.py` orchestrates the data collection process:

1. **METAR Collector**: Fetches METAR data for specified airports using the aviationweather.gov API and saves it as JSON files.

   METAR data are sampled every 15 minutes (900 seconds) and stop with the program.

2. **ADS-B Collector**: Uses the OpenSky Network API to collect real-time aircraft trajectory data and saves it as CSV files.

   ADS-B data are sampled every 30 seconds and stop with the program.

3. **Audio Stream Recorder**: Records live ATC audio streams from LiveATC.net for specified frequencies and saves them as MP3 files.

   Each audio stream is recorded for a duration of 10 minutes (600 seconds) before stopping. Then, a new recording starts.

All collected data is organized in the `results/parallel_recording/` directory with subfolders for METAR, ADS-B, and audio recordings.


## How to stop it?
There are 2 ways to stop the data collection process:

1. **Keyboard Interrupt**: If you are running the `main.py` script in a terminal, you can stop it by pressing `Ctrl + C`. This will raise a KeyboardInterrupt exception, and the script will terminate imediately.

   If you do so, partial data may be saved, but some files may be incomplete.

2. **Graceful Shutdown**: If you are running the `main.py` script in a terminal, you can gracefully stop it by pressing `q` and then `Enter`. The script will finish the current data collection cycle and then terminate.

   This method ensures that all data is properly saved and files are complete. However, it may take a bit longer to stop the script compared to a keyboard interrupt (less than 10 minutes due to audio file durations + transcription queue ending).


## File Structure

```
├── src/llm_for_atc_dataset/                     # Main package source code
│   ├── global_scraping/                           # Parallel data collection orchestration
│   │   └── parallel_recorder.py                      # Multi-threaded orchestrator for synchronized data collection
│   │                                                  # Manages METAR, ADS-B, audio, and Whisper transcription threads
│   ├── liveatc/                                   # LiveATC audio stream handling
│   │   ├── frequencies_scraping.py                   # Airport frequency data acquisition and MP3 recording
│   │   ├── mp3_open_metadata.py                      # MP3 ID3 metadata extraction (recording timestamps)
│   │   │                                              # Critical for aligning audio with absolute UTC timestamps
│   │   ├── mp3_whisper_srt.py                        # Audio transcription pipeline with Whisper integration
│   │   │                                              # Supports GPU acceleration, multiple model sizes, ATC-optimized parameters
│   │   └── __pycache__/
│   ├── metar/                                     # METAR weather data collection
│   │   ├── meteo_scraping.py                         # METAR API integration and JSON-based data fetching
│   │   │                                              # Handles synchronous sampling with configurable intervals
│   │   └── __pycache__/
│   ├── opensky_network/                           # ADS-B aircraft trajectory data
│   │   ├── kam_opensky_script.py                     # OpenSky API client for real-time aircraft tracking
│   │   │                                              # Stores CSV data with UTC timestamps
│   │   ├── other_analyze_routes.py                   # Flight route analysis and trajectory utilities
│   │   ├── test_opensky_api.py                       # API testing and validation
│   │   └── __pycache__/
│   └── __init__.py                                # Package initialization with public API exports
│
├── scripts/                                     # Entry points and standalone utilities
│   ├── main.py                                    # Primary data collection orchestrator
│   │                                              # Entry point for parallel METAR, ADS-B, and audio collection
│   ├── liveatc/                                   # LiveATC streaming scripts
│   │   └── scrap_liveatc_freq.py                     # Frequency scraping helper for testing individual streams
│   ├── metar_weather/                             # METAR collection scripts
│   │   └── scrap_metar.py                            # METAR fetching helper for testing weather data collection
│   └── opensky/                                   # ADS-B collection scripts
│       └── scrap_opensky_adsb.py                     # OpenSky data acquisition helper for testing flight tracking
│
├── models/                                      # Pre-trained model storage
│   ├── atc-whisper-medium/                        # Fine-tuned Whisper model for ATC audio (optional)
│   │   ├── config.json                               # Model configuration
│   │   ├── preprocessor_config.json                  # Audio preprocessing parameters
│   │   └── vocabulary.json                           # Token vocabulary mapping
│   └── models--Systran--faster-whisper-small/      # Cached Whisper model from HuggingFace Hub
│       └── snapshots/                                # Model snapshots (downloaded automatically)
│
├── results/                                     # Collection outputs and analysis results
│   ├── parallel_recording/                        # Synchronized multi-source recordings (main output)
│   │   ├── adsb/                                     # ADS-B flight tracking data (CSV with UTC timestamps)
│   │   ├── metar/                                    # METAR weather observations (JSON with UTC collection time)
│   │   ├── koak_del_gnd_twr/                         # KOAK delivery/ground/tower audio (MP3 with metadata timestamps)
│   │   ├── koak_norcal_app/                          # KOAK NORCAL approach audio (MP3 with metadata timestamps)
│   │   ├── ksfo_koak_norcal_dep/                     # KSFO/KOAK NORCAL departure audio (MP3 with metadata timestamps)
│   │   ├── knuq_gnd_twr/                             # KNUQ ground/tower audio (MP3 with metadata timestamps)
│   │   ├── ksfo_del_gnd(alt)_twr(alt)_2/             # KSFO delivery/ground alt/tower alt 2 audio (MP3 with metadata timestamps)
│   │   ├── ksfo_norcal_app2_l/                       # KSFO NORCAL approach 2 left audio (MP3 with metadata timestamps)
│   │   ├── ksjc_del_gnd/                             # KSJC delivery/ground audio (MP3 with metadata timestamps)
│   │   ├── ksjc_twr2/                                # KSJC tower 2 audio (MP3 with metadata timestamps)
│   └── tests/                                       # Test data snapshots
│
├── .venv/                                       # Python virtual environment (local)
├── .git/                                        # Git version control
├── .gitignore                                   # Git ignore rules
├── LICENSE                                      # Repository license
├── pyproject.toml                               # Python project configuration and dependencies
├── README.md                                    # Project documentation (this file)
└── uv.lock                                      # Dependency lock file (uv package manager)
```


## Particularly: Audio demultiplexing

This Python script allows you to record live Air Traffic Control (ATC) audio streams from [LiveATC.net](https://www.liveatc.net). It automatically fetches the direct stream URL from a PLS file and records the audio to an MP3 file for a specified duration.

### Prerequisites

Before using this script, ensure you have the following:

- **Python 3.7 or higher** installed on your system.
- **FFmpeg**: This is essential because the pydub library uses it in the background to process audio files (especially non-WAV formats like MP3). The script has been configured to look for it at `C:\Program Files\ffmpeg\bin\`.
- **An Internet connection** to access the LiveATC streams.

### Installation & Setup

Follow these steps to set up the required software and libraries.

#### 1. Install FFmpeg

The pydub library requires [FFmpeg](https://ffmpeg.org/download.html) to handle audio formats like MP3.

##### For Windows (Step-by-Step):

1. **Download**: Go to the FFmpeg download page and get the latest Windows build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/). Choose the `ffmpeg-git-full.7z` version for the most complete set of features.

2. **Extract**: Right-click the downloaded `.7z` file, use an archiver like 7-Zip, and choose "Extract here".

3. **Move & Rename**: It is recommended to rename the extracted folder to `ffmpeg` and move it to the root of your C: drive for simplicity. The code assumes the path `C:\Program Files\ffmpeg`.

4. **Add to System PATH**:
   - Open "Edit the system environment variables" from the Windows Start menu.
   - Click **Environment Variables...**.
   - Under System variables, select `Path` and click **Edit**.
   - Click **New** and add the path to the bin folder inside your FFmpeg directory (e.g., `C:\Program Files\ffmpeg\bin`).
   - Click **OK** to confirm all dialogs.

5. **Verify FFmpeg Installation**:
   Open a new Command Prompt or PowerShell window and run the command below. If successful, you will see version information.

```bash
ffmpeg -version
```

#### 2. Install Python Libraries

With Python installed, open your terminal or command prompt and install the required libraries using pip or uv:

```bash
uv venv
.venv\Scripts\activate
```

```bash
uv pip install -e .
```

### List of the frequencies to use

#### Record Different Frequencies

To record a different airport or frequency, you must modify the `pls_url` parameter inside the script's main block before running it.

| Frequency/Feed | freq | pls_url Parameter |
|---|---|---|
| KOAK (Tower, Ground, Delivery) | 118.30 / 121.10 / 121.90 / 121.75 / 127.20 | `https://www.liveatc.net/play/koak.pls` |
| NORCAL Approach (KOAK) | 124.40 / 125.35 | `https://www.liveatc.net/play/koak_app.pls` |
| NORCAL Departure (KSFO/KOAK) | 120.90 / 127.00 / 127.975 / 135.65 | `https://www.liveatc.net/play/koak_dep.pls` |
| KNUQ (Tower, Ground) | 119.55 / 121.65 | `https://www.liveatc.net/play/knuq.pls` |
| KSFO (Delivery, Ground alt, Tower alt) | 118.20 / 124.25 / 128.65 | `https://www.liveatc.net/play/ksfo_gnd2.pls` |
| KSFO NORCAL Approach 2 Left | 135.65 / 120.35 | `https://www.liveatc.net/play/ksfo_app2_l.pls` |
| KSJC (Delivery, Ground) | 118.00 / 121.70 | `https://www.liveatc.net/play/ksjc_del_gnd.pls` |
| KSJC Tower 2 | 120.70 / 124.00 | `https://www.liveatc.net/play/ksjc_twr2.pls` |

Those links towards the PLS files can be found on:
- [LiveATC.net KOAK Feed](https://www.liveatc.net/search/?icao=koak)
- [LiveATC.net KNUQ Feed](https://www.liveatc.net/search/?icao=knuq)
- [LiveATC.net KSFO Feed](https://www.liveatc.net/search/?icao=ksfo)
- [LiveATC.net KSJC Feed](https://www.liveatc.net/search/?icao=ksjc)


### "FileNotFoundError" related to FFmpeg

The most likely cause is that the script cannot find your FFmpeg installation. Check the following:

- **Verify PATH**: Ensure you added the correct FFmpeg bin folder path (e.g., `C:\Program Files\ffmpeg\bin`) to the system's Path variable and have restarted your terminal.

- **Check Script Configuration**: At the top of `test_frequencies.py`, the script explicitly tells pydub where to find FFmpeg:

```python
AudioSegment.converter = r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\Program Files\ffmpeg\bin\ffprobe.exe"
```

Make sure these paths match the actual location of `ffmpeg.exe` on your computer. If you installed FFmpeg elsewhere, update these two lines.

### Notes

**Legal & Ethical Use**: Use this tool responsibly. Recordings are for personal, educational, or research purposes only. Do not redistribute streams or use them for commercial purposes. Always comply with LiveATC.net's terms of service.

The terms of use are available here: [LiveATC Terms of Use](https://www.liveatc.net/legal/).



## Particularly: Audio transcription

This section summarizes the audio transcription pipeline structure and the extra steps sometimes needed on Windows.

### Code structure (transcription)

The transcription pipeline is implemented in the `src/joint_embedding_dataset/audio_transcription/` folder:

- `transcribe_atc.py`: main entry point that orchestrates the pipeline.
- `transcript0_config.py`: global configuration (paths, model name, toggles).
- `transcript0_utils.py`: shared helpers (temp folders, intermediate saves).
- `transcript1_audio_processor.py`: audio loading, resampling, and slicing.
- `transcript2_audio_denoiser.py`: optional denoising.
- `transcript3_overlap_detector.py`: VAD and overlap detection (pyannote).
- `transcript4_source_separator.py`: source separation for overlaps.
- `transcript5_audio_transcriber.py`: Whisper (faster-whisper) transcription.
- `transcript6_srt_generator.py`: SRT assembly and export.

### Quick install notes (Windows)

- Visual Studio Build Tools: [https://visualstudio.microsoft.com/visual-cpp-build-tools/](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
   - Required checkboxes: MSVC v142/v143 (Visual C++ 14.x) and Windows 10/11 SDK.
- If you see `No module named 'pkg_resources'`, run:

```powershell
python -m ensurepip --upgrade
python -m pip install -U "setuptools<70"
```

This restores `pkg_resources` required by `torchmetrics` when importing `pyannote.audio`.






## Particularly: ADS-B Filtering






## Particularly: Grammar Analysis

This module leverages OpenAI's Whisper model to transcribe ATC audio streams with ATC-specific optimizations. The transcription pipeline includes GPU acceleration support, multiple model size options, and generates SRT files with absolute UTC timestamps aligned to MP3 metadata.

### Model Selection & Sources

The project uses the **Whisper-small** model by default because it provides an optimal balance between speed and accuracy for ATC audio, despite being smaller and faster than larger variants. This is particularly suited for noisy air traffic control environments.

**Key Resources:**

- **OpenAI Whisper**: The foundational speech-to-text model  
  GitHub: https://github.com/openai/whisper  
  HuggingFace: https://huggingface.co/openai/whisper-small

- **Faster-Whisper**: Optimized inference implementation using CTransformers  
  GitHub: https://github.com/guillaumekln/faster-whisper  
  This is used in the codebase for improved performance and manage the downloading/usage of Whisper models.

- **ATC Fine-tuned Variant** (optional):  
  HuggingFace: https://huggingface.co/jacktol/whisper-medium.en-fine-tuned-for-ATC-faster-whisper  
  A community-contributed model specifically fine-tuned for air traffic control communications. It unfortuntately requires more computational resources and shows worse performance on our tests compared to the base small model (expecially about numbers and call signs).

- **Medium Model Option**:  
  HuggingFace: https://huggingface.co/openai/whisper-medium  
  Available for improved accuracy if resources allow

- **Large Model Option**:  
  HuggingFace: https://huggingface.co/openai/whisper-large-v3  
  Available for highest accuracy if computational resources permit


