# CITRIS ATC Voice2Trajectory — Dataset Preprocessing

This repository preprocesses raw ATC audio recordings and ADS-B trajectory data into a paired multimodal dataset ready to train a joint embedding (Voice2Trajectory) architecture.

**Inputs**: MP3 audio files from ATC radio feeds + ADS-B CSV files (latitude, longitude, altitude, speed, heading…), both timestamped and collected synchronously by the companion data collection repo [CITRIS-llm-for-atc-dataset](https://github.com/LouisBrusset/CITRIS-llm-for-atc-dataset).

**Outputs**: Sharded HDF5 files containing pairs of (audio waveform clip, ADS-B trajectory window) ready for joint embedding training.

This work is part of the [CITRIS](https://citris-uc.org/) Lab at UC Berkeley.

The technical report is available at [`reports/pipeline/report.pdf`](reports/pipeline/report.pdf).


## Table of Contents

1. [Pipeline overview](#pipeline-overview)
2. [Installation](#installation)
3. [Step 1 — Data collection](#step-1--data-collection-separate-repo)
4. [Step 2 — Audio transcription](#step-2--audio-transcription)
5. [Step 3 — ADS-B filtering](#step-3--ads-b-filtering)
6. [Step 4 — Multimodal linking](#step-4--multimodal-linking-flight--transcription)
7. [Step 5 — Joint dataset assembly](#step-5--joint-dataset-assembly-hdf5)
8. [Notebooks](#notebooks)
9. [Scripts](#scripts)
10. [File structure](#file-structure)


## Pipeline overview

```
[CITRIS-llm-for-atc-dataset repo]
        │
        ├── MP3 audio files (15-min chunks, timestamped via ID3 metadata)
        └── ADS-B CSV files (30s resolution, UTC timestamps)
                │
                ▼
  ┌─────────────────────────────────┐
  │  Step 2: Audio Transcription    │
  │  faster-whisper large-v3        │
  │  → SRT files with UTC stamps    │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │  Step 3: ADS-B Filtering        │
  │  load CSVs, extract trajectories│
  │  → per-flight 14-point windows  │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │  Step 4: Multimodal Linking     │
  │  match callsigns in SRT to      │
  │  ADS-B flights by timestamp     │
  │  → JSON match files             │
  └────────────────┬────────────────┘
                   │
  ┌────────────────▼────────────────┐
  │  Step 5: Joint Dataset Assembly │
  │  extract audio clips + traj.    │
  │  windows aligned per match      │
  │  → sharded HDF5 files           │
  └─────────────────────────────────┘
```

Each step is configured via a dedicated `*_config.py` file — see the relevant section below.


## Installation

**Prerequisites**: Python 3.12 (strict — required by torch/torchaudio CUDA wheels), FFmpeg, Visual Studio Build Tools 2022 (Windows).

### 1. Visual Studio Build Tools (Windows only)

Download from [https://visualstudio.microsoft.com/visual-cpp-build-tools/](https://visualstudio.microsoft.com/visual-cpp-build-tools/), select the **"Desktop development with C++"** workload, and check:
- MSVC v143 (Visual C++ 14.x)
- Windows 10/11 SDK

Restart after installation.

### 2. FFmpeg

Download from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) (`ffmpeg-git-full.7z`), extract to `C:\Program Files\ffmpeg`, and add `C:\Program Files\ffmpeg\bin` to your system PATH.

Verify with:
```bash
ffmpeg -version
```

### 3. Clone & install dependencies

```bash
git clone https://github.com/LouisBrusset/CITRIS-joint-embedding-dataset-preprocessing.git
cd CITRIS-joint-embedding-dataset-preprocessing
```

Using [uv](https://github.com/astral-sh/uv) (recommended):
```bash
pipx install uv
uv venv --python 3.12
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\Activate.ps1     # Windows PowerShell
uv pip install -e .
```

### 4. HuggingFace token

The transcription pipeline uses pyannote models that require a HuggingFace token. Create a file at:
```
src/joint_embedding_dataset/audio_transcription/huggingface_token.json
```
with:
```json
{ "token": "hf_your_token_here" }
```
Get your token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

### Troubleshooting: `No module named 'pkg_resources'`

```powershell
python -m ensurepip --upgrade
python -m pip install -U "setuptools<70"
```

This restores `pkg_resources` required by `torchmetrics` (pulled in by `pyannote.audio`).


## Step 1 — Data Collection (separate repo)

Raw data (audio + ADS-B) is collected by a separate repository: [CITRIS-llm-for-atc-dataset](https://github.com/LouisBrusset/CITRIS-llm-for-atc-dataset).

Clone and run that repo first. It launches three parallel collectors:
- **Audio**: records 15-min MP3 chunks from LiveATC.net streams; timestamps are stored in MP3 ID3 metadata
- **ADS-B**: polls the OpenSky Network API every 30 s, saves CSV snapshots with UTC timestamps
- **METAR**: fetches weather observations every 15 min (not used in the preprocessing pipeline)

Once collection is done, note where the data was saved and update the `INPUT_DIR` (and related path parameters) in each step's config file accordingly — they currently point to the paths used during the initial dataset build (`D:/dataset_joint_voice_trajectory_v1/…`) and will need to be changed to wherever your data lives.

| Config file | Parameters to update |
|---|---|
| `audio_transcription/transcript0_config.py` | `INPUT_DIR`, `OUTPUT_DIR` |
| `ads_b_filtering/ads_b_config.py` | `INPUT_DIR`, `OUTPUT_DIR` |
| `multimodal_linking/srt_config.py` | `TOWER_NAME`, `INPUT_DIR`, `LINKING_OUTPUT_DIR` |
| `save_joint_dataset/joint_config.py` | `TOWER_NAME`, `DATAVOICE_DIR`, `DATATRAJECTORY_DIR`, `INPUT_DIR`, `OUTPUT_DIR` |

Supported feeds (Bay Area airports):

| Feed name (`TOWER_NAME`) | Frequencies | PLS URL |
|---|---|---|
| `koak_del_gnd_twr` | 118.30 / 121.10 / 121.90 / 121.75 / 127.20 | `https://www.liveatc.net/play/koak.pls` |
| `koak_norcal_app` | 124.40 / 125.35 | `https://www.liveatc.net/play/koak_app.pls` |
| `ksfo_koak_norcal_dep` | 120.90 / 127.00 / 127.975 / 135.65 | `https://www.liveatc.net/play/koak_dep.pls` |
| `knuq_gnd_twr` | 119.55 / 121.65 | `https://www.liveatc.net/play/knuq.pls` |
| `ksfo_del_gnd_alt__twr_alt__2` | 118.20 / 124.25 / 128.65 | `https://www.liveatc.net/play/ksfo_gnd2.pls` |
| `ksfo_norcal_app2_l` | 135.65 / 120.35 | `https://www.liveatc.net/play/ksfo_app2_l.pls` |
| `ksjc_del_gnd` | 118.00 / 121.70 | `https://www.liveatc.net/play/ksjc_del_gnd.pls` |
| `ksjc_twr2` | 120.70 / 124.00 | `https://www.liveatc.net/play/ksjc_twr2.pls` |

**Legal note**: recordings are for personal research use only. See [LiveATC Terms of Use](https://www.liveatc.net/legal/).


## Step 2 — Audio Transcription

**Module**: `src/joint_embedding_dataset/audio_transcription/`

**Entry point**: `transcript6_srt_generator.py` (orchestrates everything; uses `transcript5_audio_transcriptor.py` internally).

**What it does**: Iterates over MP3 audio files, transcribes each with Whisper, and writes a single merged SRT file with absolute UTC timestamps (derived from MP3 ID3 metadata). The SRT file is later consumed by the linking step.

**Run**:
```bash
uv run src/joint_embedding_dataset/audio_transcription/transcript6_srt_generator.py
```
Or the sequential fallback (slower, no parallelism):
```bash
uv run src/joint_embedding_dataset/audio_transcription/transcript6_srt_generator_non_parallel.py
```

### Config: `transcript0_config.py`

| Parameter | Default | Description |
|---|---|---|
| `TOWER_NAME` | `"koak_del_gnd_twr"` | Identifier for the radio feed being processed. Used in output filenames. |
| `INPUT_DIR` | `D:/dataset_joint_voice_trajectory_v1/{TOWER_NAME}/` | Directory containing the MP3 audio files to transcribe. |
| `OUTPUT_DIR` | `D:/dataset_joint_voice_trajectory_v1/transcriptions/` | Where SRT output files are written. |
| `SAVE_INTERMEDIATE` | `False` | If `True`, saves intermediate per-segment JSON files to `TEMP_DIR` for debugging. |
| `DENOISE` | `True` | Enable audio denoising before transcription. |
| `DENOISE_METHOD` | `"spectral"` | Denoising algorithm: `"spectral"` (fast, spectral subtraction), `"demucs"` (slower, neural), or `"none"`. |
| `WHISPER_MODEL` | `"large-v3"` | Whisper model size. Options: `"small"`, `"medium"`, `"large-v2"`, `"large-v3"`. Larger = better accuracy, slower. |
| `SOURCE_LANGUAGE` | `"en"` | Language hint passed to Whisper. |
| `INITIAL_PROMPT` | ATC terms string | Seed text given to Whisper to bias it toward ATC vocabulary (callsigns, runway, heading…). |
| `RESUME` | `True` | Skip MP3 files already transcribed (JSON in `TEMP_DIR`). Set to `False` to force full re-transcription. |
| `ATC_VAD_PARAMS` | see below | Silero VAD parameters tuned for ATC audio. |

**VAD parameters** (`ATC_VAD_PARAMS`):

| Key | Value | Description |
|---|---|---|
| `threshold` | `0.3` | Speech probability threshold (lower = more aggressive speech detection). ATC has a lot of background noise, so 0.3 is more permissive than the default 0.5. |
| `min_speech_duration_ms` | `50` | Minimum length for a detected speech segment (ms). Short to catch brief callsigns. |
| `max_speech_duration_s` | `30` | Maximum segment length before forced split. |
| `min_silence_duration_ms` | `300` | Minimum silence gap between two speech segments. |
| `speech_pad_ms` | `800` | Padding added around detected speech to avoid clipping. |

**Device selection**: The config auto-detects CUDA → DirectML → CPU. To force a device, set `DEVICE = get_available_device(force_device="cpu")` (or `"cuda"`, `"dml"`).

**Model notes**:
- `large-v3` is the default and gives best accuracy for callsign recognition.
- The ATC fine-tuned variant (`jacktol/whisper-medium.en-fine-tuned-for-ATC-faster-whisper`) was tested but performed **worse** on numbers and callsigns — not recommended.
- Models are cached under `models/huggingface/` and `models/whisper/` automatically.

> **Note on unused modules**: The files `transcript1_audio_processor.py`, `transcript2_audio_denoiser.py`, `transcript3_overlap_detector.py`, and `transcript4_source_separator.py` exist in the codebase (audio loading, denoising, overlap detection via pyannote, source separation via ConvTasNet) but are **not used** in the active pipeline. The transcription is handled end-to-end by `transcript5_audio_transcriptor.py` with built-in VAD. These modules were earlier-stage experiments.


## Step 3 — ADS-B Filtering

**Module**: `src/joint_embedding_dataset/ads_b_filtering/`

**Entry point**: `prediction_dataset_building.py`

**What it does**: Loads raw ADS-B CSVs (one per 30s collection interval), groups them by callsign/ICAO to reconstruct individual flight tracks, applies coordinate transforms, and extracts fixed-length trajectory windows (14 points per window).

**Run**:
```bash
uv run src/joint_embedding_dataset/ads_b_filtering/prediction_dataset_building.py
```

### Config: `ads_b_config.py`

| Parameter | Default | Description |
|---|---|---|
| `INPUT_DIR` | `D:/dataset_joint_voice_trajectory_test/ads_b_3_22_2026` | Directory containing raw ADS-B CSV files. |
| `OUTPUT_DIR` | `results/filtered_trajectory/` | Where processed trajectory data is saved. |
| `SAVE_INTERMEDIATE` | `True` | Save intermediate per-flight DataFrames to `TEMP_DIR` for debugging. |
| `SPEED_IN_CARTESIAN` | `True` | Convert speed + heading into Cartesian velocity components `(vx, vy, vz)`. |
| `POS_IN_CARTESIAN` | `True` | Convert `(latitude, longitude)` to ECEF Cartesian coordinates `(x, y, z)`. |

**Output trajectory features** (when both Cartesian options are enabled): `[timestamp, x, y, z, vx, vy, vz]` → 7 features per point, 14 points per window.


## Step 4 — Multimodal Linking (flight ↔ transcription)

**Module**: `src/joint_embedding_dataset/multimodal_linking/`

**Entry point**: `link_flight_to_transcription.py`

**What it does**: For each known ADS-B flight (identified by callsign + time range), searches the SRT transcription file for matching callsign mentions within a time window. Uses phonetic alphabet normalization (`Alpha` → `A`, etc.) and airline telephony code mappings (`"United" → "UAL"`) to handle the many ways callsigns appear in speech. Outputs a JSON file of confirmed matches.

This is an **ADS-B-first** approach: it starts from known flights and searches transcriptions, rather than the reverse. The file `link_transcription_to_flight.py` implements the reverse approach but is not the one used in the final pipeline.

**Run**:
```bash
uv run src/joint_embedding_dataset/multimodal_linking/link_flight_to_transcription.py
```

### Config: `srt_config.py`

| Parameter | Default | Description |
|---|---|---|
| `TOWER_NAME` | `None` (set to a feed name) | Which radio feed to process. Must match the SRT filename and the ADS-B data. Set to one of the commented options: `"koak_del_gnd_twr"`, `"knuq_gnd_twr"`, `"ksjc_twr2"`, etc. |
| `INPUT_DIR` | `D:/dataset_joint_voice_trajectory_v1/transcriptions/` | Directory containing the SRT transcription files. |
| `LINKING_OUTPUT_DIR` | `D:/…/transcript_callsign_detections/{TOWER_NAME}` | Where the JSON match files are written. |
| `SEARCH_WINDOW_BEFORE_START_MINUTES` | `1` | Minutes before the ADS-B flight start to begin searching for callsign mentions. |
| `SEARCH_WINDOW_AFTER_END_MINUTES` | `1` | Minutes after the ADS-B flight end to stop searching. |
| `ENABLE_CONSECUTIVE_PAIR_SEARCH` | `True` | Also search across consecutive SRT subtitle pairs (handles callsigns split across subtitle boundaries). |
| `MIN_SUFFIX_CHARS_FOR_PARTIAL` | `3` | Minimum characters required for a partial suffix match (e.g., last 3 chars of a callsign number). |
| `MAX_SUFFIX_CHARS_FOR_PARTIAL` | `5` | Maximum characters considered for partial suffix matching. |

**Vocabulary mapping files** (`multimodal_linking/vocabulary_mapping/`):
- `telephony_to_3ltr.json` — maps airline telephony names ("United", "Delta"…) to ICAO 3-letter codes ("UAL", "DAL"…)
- `3ltr_to_telephony.json` — reverse mapping
- `phonetic_to_alphanumeric.json` — maps NATO phonetic words ("Alpha", "Bravo"…) to letters/digits

**Flight callsign reference file** (`data/others/flight_callsigns.csv`):
Pre-extracted table of all known flights (columns: `icao24, callsign, timestamp_start, timestamp_end`), built once by `scripts/random_script/extract_flights_callsigns_parallel.py` from the raw ADS-B snapshots. The linking step reads this file to iterate over known flights and search for matching callsign mentions in the SRT transcriptions. This file is versioned in the repository so the linking step can run without re-running the extraction scripts.


## Step 5 — Joint Dataset Assembly (HDF5)

**Module**: `src/joint_embedding_dataset/save_joint_dataset/`

**Entry point**: `joint_voices_and_trajectories.py`

**What it does**: For each confirmed flight-transcription match (from Step 4), extracts the corresponding audio clip from the MP3 files and retrieves the ADS-B trajectory window centered on that utterance. Saves everything into sharded HDF5 files.

**Run**:
```bash
uv run src/joint_embedding_dataset/save_joint_dataset/joint_voices_and_trajectories.py
```

### Config: `joint_config.py`

| Parameter | Default | Description |
|---|---|---|
| `TOWER_NAME` | `"ksjc_twr2"` | Which feed to process. Choose from the commented options above. |
| `DATAVOICE_DIR` | `D:/dataset_joint_voice_trajectory_v1/{TOWER_NAME}` | Directory with the original MP3 audio files. |
| `DATATRAJECTORY_DIR` | `D:/dataset_joint_voice_trajectory_v1/adsb` | Directory with raw ADS-B CSVs. |
| `INPUT_DIR` | `D:/…/transcript_callsign_detections/{TOWER_NAME}` | JSON match files from Step 4. |
| `OUTPUT_DIR` | `D:/joint_dataset_voice_traj_v2/{TOWER_NAME}` | Where HDF5 output shards are written. |
| `SAVE_INTERMEDIATE` | `True` | Save per-sample debug info. |
| `DATE_START` / `DATE_END` | `"2026-02-12T00:00:00"` / `"2026-02-13T00:00:00"` | Optional date filter — only samples whose timestamps fall in this range are processed. Set both to `None` to process everything. |

**HDF5 output format** per shard (max ~16 min of audio per file):
- `waveforms` — variable-length int16 arrays at 16 kHz mono
- `trajectories` — float32 arrays of shape `(N, 14, 7)` — 14-point window, 7 features: `[timestamp, lat/x, lon/y, alt/z, velocity/vx, track/vy, vertical_rate/vz]`
- `metadata` — JSON per sample (callsign, timestamps, source file…)

**Trajectory window**: 9 points before + current point + 4 points after the utterance midpoint. Pulled from ADS-B data within ±15 min before / ±3 min after phrase start.


## Notebooks

Two notebooks are available under `notebooks/`:

- **`visualization_communication_per_flights.ipynb`** — Explores the SRT transcriptions grouped by detected flights. Useful for inspecting linking quality and callsign detection.
- **`visualization_joint_dataset.ipynb`** — Visualizes the final HDF5 dataset: plays audio clips and plots the corresponding ADS-B trajectory windows side by side.


## Scripts

The `scripts/` folder contains standalone utilities that don't belong to the main pipeline but were used to prepare or inspect data.

### `scripts/random_script/` — Flight extraction utilities

These scripts build the `flight_callsigns.csv` file consumed by the multimodal linking step. They read raw ADS-B CSV snapshots and reconstruct individual flight records with start/end timestamps. A new flight is detected when the ICAO24 or callsign changes, or when the gap between two consecutive ADS-B pings exceeds 1 hour.

| Script | Description |
|---|---|
| `extract_flights_callsigns_.py` | Sequential version. Reads `flight_log-{i}.csv` files, outputs `data/flight_callsigns_2.csv` with columns `[icao24, callsign, timestamp_start, timestamp_end]`. |
| `extract_flights_callsigns_parallel.py` | Parallelized version (ThreadPoolExecutor). Processes each CSV in parallel, deduplicates overlapping records across files, outputs final `data/flight_callsigns.csv`. Preferred for large datasets. |
| `extract_unique_callsigns.py` | Extracts all unique callsigns from the flight logs to `data/unique_callsigns.txt`. |
| `extract_telephonny_3ltr.py` | Web scraper against the FAA telephony table — regenerates the `telephony_to_3ltr.json` vocabulary mapping file used in the linking step. |

### `scripts/` — Transcription variants for remote machines

The main transcription pipeline (`transcript6_srt_generator.py`) was designed for local Windows use. For longer runs on Linux servers or Google Colab, standalone self-contained variants were written directly in `scripts/`:

| Script | Platform | Key differences vs. main pipeline |
|---|---|---|
| `audio_to_transcription_1_tower_LINUX.py` | Linux | Hardcoded model cache at `/Data/mathurin.petit/models`. In-memory only — all results accumulate before a single final SRT write. No resume. |
| `audio_to_transcription_1_tower_LINUX1.py` | Linux | Adds checkpoint/resume: saves a JSON snapshot of completed records next to the output SRT. Supports `--no-resume` to force a full restart. Min free VRAM default: 6 GB. |
| `audio_to_transcription_1_tower_LINUX2.py` | Linux | Most production-ready Linux variant. Uses per-file temp JSON files (like the main pipeline) for granular recovery. Handles Ctrl+C cleanly. Writes SRT every 500 files. CLI: `--temp-dir`, `--num-workers`, `--min-free-vram-gb`, `--quiet`. |
| `audio_to_transcription_1_tower_COLLAB.py` | Google Colab | Model cache on Google Drive (`/content/drive/MyDrive/models`). HF token read from Colab secrets. Otherwise equivalent to LINUX2. |

All Linux/Colab variants share the same VAD parameters and Whisper model (`large-v3`) as the main pipeline.

### `scripts/gpu_tests/` — GPU diagnostic scripts

| Script | Description |
|---|---|
| `gpu_nvidia_test.py` | Reports NVIDIA GPU properties (memory, compute capability, SM count) and runs an `nvidia-smi` query for temperature, utilization, and power draw. Useful to verify CUDA is available before a long transcription run. |
| `gpu_intel_test.py` | Equivalent diagnostic for Intel Arc GPUs via PyTorch DirectML. Runs a matrix multiplication benchmark and a small training loop to confirm the Intel GPU is usable. |

### `scripts/transcription/` — Quick test scripts

| Script | Description |
|---|---|
| `test_transcription.py` | Minimal integration test: transcribes a single hardcoded MP3 and prints the segments. Useful for sanity-checking after a fresh install. |
| `print_callsigns.py` | Loads one ADS-B CSV and prints the unique callsigns — quick dataset inspection. |


## File Structure

```
CITRIS-joint-embedding-dataset-preprocessing/
│
├── src/
│   └── joint_embedding_dataset/          # Main Python package
│       │
│       ├── audio_transcription/          # Step 2: transcription pipeline
│       │   ├── transcript0_config.py         # ← Config for this step
│       │   ├── transcript0_utils.py          # Shared helpers (dirs, SRT formatting…)
│       │   ├── transcript5_audio_transcriptor.py  # Whisper transcription (faster-whisper)
│       │   ├── transcript6_srt_generator.py       # ← Entry point (parallel)
│       │   └── transcript6_srt_generator_non_parallel.py  # Sequential fallback
│       │
│       ├── ads_b_filtering/              # Step 3: ADS-B processing
│       │   ├── ads_b_config.py               # ← Config for this step
│       │   ├── geometric_transformations.py  # lat/long & speed → Cartesian
│       │   └── prediction_dataset_building.py # ← Entry point
│       │
│       ├── multimodal_linking/           # Step 4: flight ↔ transcription matching
│       │   ├── srt_config.py                 # ← Config for this step
│       │   ├── link_flight_to_transcription.py  # ← Entry point (ADS-B-first)
│       │   ├── link_transcription_to_flight.py  # Alternative approach (not used)
│       │   └── vocabulary_mapping/
│       │       ├── telephony_to_3ltr.json       # Airline names → ICAO codes
│       │       ├── 3ltr_to_telephony.json        # Reverse mapping
│       │       └── phonetic_to_alphanumeric.json # NATO phonetic → alphanumeric
│       │
│       └── save_joint_dataset/           # Step 5: HDF5 dataset assembly
│           ├── joint_config.py               # ← Config for this step
│           └── joint_voices_and_trajectories.py  # ← Entry point
│
├── src/tests/                            # Pytest test suites
│   ├── test_audio_transcription/
│   ├── test_ads_b_filtering/
│   └── test_transcription_formating/
│
├── scripts/                              # Standalone utilities (not part of the main pipeline)
│   ├── audio_to_transcription_1_tower_LINUX.py   # Transcription variant for Linux (in-memory)
│   ├── audio_to_transcription_1_tower_LINUX1.py  # Linux variant with checkpoint/resume
│   ├── audio_to_transcription_1_tower_LINUX2.py  # Linux variant with temp files + Ctrl+C handling
│   ├── audio_to_transcription_1_tower_COLLAB.py  # Google Colab variant (Google Drive models)
│   ├── random_script/                    # ADS-B flight extraction utilities
│   │   ├── extract_flights_callsigns_.py         # Build flight_callsigns.csv (sequential)
│   │   ├── extract_flights_callsigns_parallel.py # Build flight_callsigns.csv (parallel, preferred)
│   │   ├── extract_unique_callsigns.py           # Dump unique callsigns from ADS-B logs
│   │   └── extract_telephonny_3ltr.py            # Scrape FAA telephony→3LTR mapping
│   ├── gpu_tests/                        # GPU diagnostic scripts
│   │   ├── gpu_nvidia_test.py            # NVIDIA CUDA benchmark + nvidia-smi stats
│   │   └── gpu_intel_test.py             # Intel Arc DirectML benchmark
│   └── transcription/                    # Quick test/inspection scripts
│       ├── test_transcription.py         # Transcribe one MP3 and print results
│       └── print_callsigns.py            # Print unique callsigns from one ADS-B CSV
│
├── notebooks/                            # Jupyter exploration notebooks
│   ├── visualization_communication_per_flights.ipynb
│   └── visualization_joint_dataset.ipynb
│
├── reports/
│   └── pipeline/
│       ├── report.pdf                    # Technical pipeline report
│       └── figures/                      # TikZ source diagrams
│
├── data/
│   ├── raw_audio/                        # Raw MP3 input (or use external path in config)
│   ├── raw_trajectory/                   # Raw ADS-B CSV input (or use external path)
│   └── others/                           # Static reference files (versioned)
│       └── flight_callsigns.csv          # Pre-extracted flight records used by the linking step
│
├── models/
│   ├── atc-whisper-medium/               # Optional ATC fine-tuned Whisper variant
│   └── huggingface/                      # Auto-cached HuggingFace models
│
├── results/                              # Pipeline intermediate outputs
│   ├── parallel_recording/               # Raw synchronized recordings
│   ├── filtered_trajectory/              # ADS-B filtered output (Step 3)
│   ├── transcriptions/                   # SRT files (Step 2)
│   ├── transcriptions_normalized/        # Normalized transcriptions
│   ├── multimodal_linking/               # JSON match files (Step 4)
│   └── linking/                          # Temp linking files
│
├── pyproject.toml                        # Dependencies & project metadata
├── uv.lock                               # Locked dependency versions
└── makefile                              # Test runner shortcuts
```


