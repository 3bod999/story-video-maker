# Story Video Maker

A single-file Flask web app that turns a background video into a finished, caption-heavy 1080×1920 "storytime" short.

Upload one or more background clips in the browser. The app then:

1. Writes a first-person story, a title, and a comment-bait description with hashtags using a local [Ollama](https://ollama.com/) model.
2. Narrates the story with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (CustomVoice).
3. Aligns word-by-word captions using [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
4. Renders a 9:16 video with a title card, animated captions, and loudness-normalized audio (`-14 LUFS`).
5. Optionally uploads the finished video to YouTube Shorts.

Everything runs locally through a browser UI — no API keys are needed for video generation (Ollama and the TTS model run on your machine). Only the optional YouTube upload needs Google OAuth credentials.

**Repository:** [github.com/3bod999/story-video-maker](https://github.com/3bod999/story-video-maker) · Owner: [@3bod999](https://github.com/3bod999) · Default branch: `main`

---

## Table of contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Web UI walkthrough](#web-ui-walkthrough)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Caption sync notes](#caption-sync-notes)
- [YouTube upload](#youtube-upload)
- [Project layout](#project-layout)
- [Results](#results)
- [HTTP endpoints](#http-endpoints)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

- **AI story pipeline** — Ollama (`llama3.2` by default) writes the story, title, and description. Falls back to a built-in story if Ollama is unavailable.
- **Natural narration** — Qwen3-TTS CustomVoice with 9 selectable speakers and adjustable speed.
- **Word-by-word captions** — Whisper word timings are aligned back to the *script's* spelling, so caption text stays correct even when Whisper mishears a word.
- **Broadcast-safe audio** — a second FFmpeg pass applies `loudnorm=I=-14:TP=-1.5:LRA=11`.
- **Vertical output** — 1080×1920, 30 fps, H.264 + AAC, `+faststart`.
- **Title card** — wraps on word boundaries, shrinks very long words to fit.
- **Batch production** — up to 50 videos per job, each with its own `.mp4` and `.txt`, from a single topic, a topic list, or AI-invented topics.
- **Caption style controls** — font size, colors, stroke, highlight-every-N-words, vertical position, uppercase toggle, title card toggle.
- **Optional YouTube upload** — per-video button or automatic upload for every finished video; private/unlisted/public privacy control.

---

## Requirements

- Python 3.10+ (3.11 recommended)
- [Ollama](https://ollama.com/) running locally, with `llama3.2` pulled
- FFmpeg (bundled automatically via `imageio-ffmpeg`)
- Enough RAM/disk for the Qwen3-TTS weights (the model is loaded once and kept in memory for the session)
- A Google Cloud project only if you want YouTube uploads

Python packages:

| Package | Purpose |
| --- | --- |
| `flask` | Web UI and background jobs |
| `moviepy` | Video composition, text overlays, cropping |
| `faster-whisper` | Word-level speech timings |
| `ollama` | Story, title, description, topic generation |
| `numpy` | Audio analysis and timing math |
| `torch` | Backend for Qwen3-TTS |
| `soundfile` | Writing narration WAV files |
| `qwen-tts` | Narration voice |
| `pillow` | Font measurement and wrapping |
| `imageio-ffmpeg` | Bundled FFmpeg binary |
| `google-api-python-client`, `google-auth-oauthlib` | **Optional** — YouTube upload only |

---

## Installation

```bash
git clone https://github.com/3bod999/story-video-maker.git
cd story-video-maker

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install flask moviepy faster-whisper ollama numpy torch soundfile qwen-tts pillow imageio-ffmpeg
pip install google-api-python-client google-auth-oauthlib   # optional: YouTube upload

ollama pull llama3.2
```

Or install from the pinned list:

```bash
pip install -r requirements.txt
```

The first TTS run downloads the `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` weights; the first Whisper run downloads the `small` model. Both are cached afterwards.

---

## Usage

```bash
python story_video_app.py
```

Then open **http://127.0.0.1:5000** (the app tries to open it in your browser automatically).

The server listens on `127.0.0.1:5000` only. Stop it with `Ctrl+C`.

---

## Web UI walkthrough

1. **Background video(s)** — click or drop one or more clips. MP4, MOV, MKV, WEBM, AVI, and M4V are accepted. With multiple clips, one is chosen at random per video. Portrait footage works best; landscape is center-cropped to 9:16.
2. **How many videos?** — 1–50, and a topic mode:
   - *Same topic for all* — one topic string reused for every story.
   - *My topic list* — one topic per line; `#` lines are ignored. If you request more videos than lines, topics repeat with freshly generated stories. You can load the list from a `.txt` file.
   - *AI picks different topics* — Ollama invents a distinct premise for each video; seed topics fill the gaps if Ollama returns too few.
3. **Voice / speed / length** — pick a Qwen speaker, narration speed (0.5–2.0), and target story length (short ~30 s, medium ~45 s, long ~65 s).
4. **Caption style** — live phone preview; font size, vertical position, text/outline/highlight colors, outline width, highlight interval, uppercase, title-card color and toggle.
5. **Optional YouTube upload** — connect your account once, then use the per-video upload button or "upload every video automatically".
6. Click **Generate**. Progress is streamed from the background worker; a **Stop** button skips the remaining videos in the batch (the current one finishes).

Each finished video is saved under `output/<timestamp>/` as `NN_<slug>.mp4` plus a `.txt` file containing the title, description, story, and the settings used.

---

## Configuration

All settings live in one block at the top of `story_video_app.py`. The most useful ones:

| Setting | Default | Meaning |
| --- | --- | --- |
| `USE_OLLAMA` | `True` | `False` uses the built-in example story/title/description. |
| `OLLAMA_MODEL` | `llama3.2` | Model used for story/title/description/topics. |
| `STORY_WORDS` | `130` | Target story length (overridable in the UI). |
| `VOICE` | `ryan` | Qwen3-TTS speaker name (lowercase). |
| `SPEED` | `1.3` | Narration speed via FFmpeg `atempo`. |
| `OUT_W`, `OUT_H`, `FPS` | `1080`, `1920`, `30` | Output geometry. |
| `BITRATE` | `8000k` | H.264 target bitrate. |
| `LOUDNORM` | `loudnorm=I=-14:TP=-1.5:LRA=11` | Final loudness pass. |
| `CAPTIONS` | `True` | Enable word-by-word captions. |
| `FONT_CANDIDATES` | Windows/Linux font paths | First existing `.ttf` wins. |
| `FONT_SIZE`, `COLOR`, `STROKE_*` | `130`, white, black/8 | Caption appearance. |
| `HIGHLIGHT_COLOR`, `HIGHLIGHT_EVERY` | yellow, `0` | Highlight every Nth word (`0` disables). |
| `UPPERCASE`, `Y_POSITION` | `True`, `0.58` | Caption casing and vertical position. |
| `MAX_GAP`, `MIN_WORD_DUR` | `0.25`, `0.08` | Caption timing constraints. |
| `WHISPER_MODEL` | `small` | `tiny`/`base`/`small`/`medium` (overridable in the UI). |
| `CAPTION_OFFSET` | `0.0` | Shift **all** captions earlier (negative) or later (positive), in seconds. |
| `TITLE_CARD`, `TITLE_DURATION` | `True`, `2.5` | Opening title card. |
| `MAX_VIDEOS` | `50` | Batch size cap. |

---

## How it works

For each video the worker calls `run_pipeline()` in order:

1. **Story** — `generate_story()` sends `STORY_PROMPT` to Ollama, then `TITLE_PROMPT` for the title. `_clean_llm_text()` strips markdown and stray label lines. On any failure it falls back to the built-in story.
2. **Description** — `generate_description()` produces one or two punchy sentences plus five hashtags including `#aita` and `#storytime`.
3. **Narration** — `_load_qwen()` lazily loads the TTS model once; `generate_custom_voice()` produces the WAV, then FFmpeg `atempo` applies the speed change. Falls back to the `ryan` speaker if the chosen one fails.
4. **Word timings** — `transcribe_words()` runs faster-whisper on 16 kHz audio decoded by FFmpeg. `align_script_to_asr()` uses `difflib.SequenceMatcher` to map Whisper's times onto the script's correctly spelled words.
5. **Video** — `to_vertical()` scales and center-crops the background clip; the clip is trimmed or looped to the audio length. `build_video()` stacks a title card and one `TextClip` per word into a `CompositeVideoClip` and writes the intermediate render.
6. **Loudness** — `normalize_loudness()` copies the video stream untouched and re-encodes only the audio with `loudnorm`, producing the final `output_final.mp4`.

One batch runs at a time (`RUN_LOCK`), because the renderer uses module-level settings that the style controls mutate. Input clips are deleted when a job finishes.

---

## Caption sync notes

These fixes are baked into this version:

- Whisper receives audio decoded by **FFmpeg** (`load_audio_16k()`), not `moviepy`'s `to_soundarray(fps=16000)`, which returned silence for 44.1 kHz clips and made every caption flash by in the first ~2 seconds.
- If Whisper output is unusable (`asr_is_trustworthy()`), captions are spread over the real audible speech span (`speech_span()`) instead.
- Script words Whisper missed are no longer dropped — `align_script_to_asr()` handles `replace` and `delete` opcodes by distributing words across the relevant gap.
- Titles wrap on word boundaries and very long words shrink to fit the frame.
- `CAPTION_OFFSET` lets you nudge all captions earlier (negative) or later (positive).
- `finalize_words()` keeps timings monotonic, non-overlapping, at least `MIN_WORD_DUR` long, and clamped to the audio duration.

---

## YouTube upload

This feature is optional and needs Google OAuth.

1. In [Google Cloud Console](https://console.cloud.google.com/):
   - Create/select a project and enable **YouTube Data API v3**.
   - Go to **Credentials → Create credentials → OAuth client ID → Desktop app**.
   - Download the JSON and save it next to the script as **`client_secrets.json`**.
2. In the web UI, open **YouTube upload** and click **Connect YouTube account**. A browser window asks you to sign in once.
3. The login is cached in **`youtube_token.json`** (permissions set to `0600`) and refreshed automatically, so you only sign in once.
4. Every finished video gets an **Upload to YouTube** button, or tick **Upload every video automatically** and choose private/unlisted/public.

Notes and limits:

- **Keep `client_secrets.json` and `youtube_token.json` private** — never commit them. Both are ignored by `.gitignore`.
- Unverified API projects are forced to **private** by YouTube, and the default quota is roughly **6 uploads/day**.
- Uploads are serialized with `YT_UPLOAD_LOCK` and use a resumable upload with exponential-backoff retries. `#Shorts` is appended automatically if missing.
- `uploadLimitExceeded` / `quotaExceeded` errors are surfaced in the UI with a clear message.

---

## Project layout

```
story-video-maker/
├── story_video_app.py   # the entire application (web UI + pipeline)
├── README.md            # this file
├── requirements.txt     # Python dependencies
├── .gitignore           # generated media, secrets, caches
├── results/             # put sample results / screenshots here for the README
├── web_jobs/            # temporary uploads and renders (created at runtime)
└── output/
    └── 2026-12-10_143012/
        ├── 01_aita-for-refusing-to-pay.mp4
        ├── 01_aita-for-refusing-to-pay.txt
        └── ...
```

`web_jobs/`, `output/`, `client_secrets.json`, and `youtube_token.json` are all created/generated at runtime and are not tracked by Git.

---

## Results

Generated videos are written to `output/<timestamp>/` as one `.mp4` and one matching `.txt` per video (the `.txt` holds the title, description, story, and settings used). Those batches are ignored by Git.

Use the tracked **`results/`** folder for anything you want to keep in the repository — for example a sample finished short, before/after screenshots, or a screenshot of the web UI. Drop your files there and reference them from this README, e.g.:

```markdown
![Sample output](results/sample-output.png)
```

The folder currently contains a `.gitkeep` file so it exists in a fresh clone; replace it with your own results whenever you're ready.

---

## HTTP endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web UI |
| `POST` | `/generate` | Start a batch job (multipart form data) |
| `GET` | `/status/<job_id>` | Poll job progress and per-video items |
| `POST` | `/cancel/<job_id>` | Skip remaining videos in a job |
| `GET` | `/video/<job_id>/<i>?dl=1` | Stream or download a finished video |
| `POST` | `/open-folder/<job_id>` | Open the output folder in the file manager |
| `GET` | `/youtube/status` | OAuth secrets/token state |
| `POST` | `/youtube/login` | Start browser sign-in in a background thread |
| `POST` | `/youtube/upload/<job_id>/<i>` | Upload one finished video |

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "ollama failed … using fallback story" | Start Ollama (`ollama serve`) and run `ollama pull llama3.2`. |
| "decoded narration is silent" | Check the generated voice WAV; confirm FFmpeg is available via `imageio-ffmpeg`. |
| "No font from FONT_CANDIDATES found" | Set a valid absolute `.ttf` path in `FONT_CANDIDATES`. |
| Captions appear late/early | Change `CAPTION_OFFSET` (e.g. `-0.05` for earlier). |
| Captions flash by at the start | This version fixes the MoviePy silence bug; make sure you are not using an older copy. |
| TTS speaker error | The code retries with `ryan`; set `VOICE = "ryan"` explicitly if needed. |
| "YouTube upload limit / daily quota reached" | Unverified projects allow ~6 uploads/day; wait or request quota verification. |
| Video upload rejected | Max upload is 4 GB; supported extensions are MP4/MOV/MKV/WEBM/AVI/M4V. |
| Rendering is slow | Expected — words are rendered as individual text layers; CPU TTS and Whisper also take time. |

---

## License

No license has been added yet. Add a `LICENSE` file (for example MIT) before publishing, or keep this repository private.
