"""
Story Video Maker - ONE script.
Upload a background video in the browser -> Ollama writes story + title + description
-> Qwen3-TTS narration -> word-by-word captions -> 1080x1920 video.

Setup (once):
    pip install flask moviepy faster-whisper ollama numpy torch soundfile qwen-tts pillow imageio-ffmpeg
    pip install google-api-python-client google-auth-oauthlib      # only needed for YouTube upload
    ollama pull llama3.2
Run:
    python story_video_app.py      then open http://127.0.0.1:5000

YouTube upload (optional):
  * Google Cloud Console -> enable 'YouTube Data API v3' -> Credentials -> OAuth client ID ->
    'Desktop app' -> download the JSON and save it as client_secrets.json next to this script.
  * In the page open 'YouTube upload' and click 'Connect YouTube account' (a browser window asks you to
    sign in once; the login is cached in youtube_token.json - keep that file private).
  * Every finished video gets an 'Upload to YouTube' button, or tick 'Upload every video automatically'.
  * Unverified API projects are forced to 'private' by YouTube, and the default quota is ~6 uploads/day.

Caption sync notes (fixed in this version):
  * Whisper now gets audio decoded by ffmpeg (moviepy's to_soundarray(fps=16000) returned silence,
    which made every caption flash by in the first ~2 s).
  * If Whisper output is unusable, captions are spread over the real speech span instead.
  * Script words Whisper missed are no longer dropped.
  * Title wraps on word boundaries; very long words shrink to fit the frame.
  * CAPTION_OFFSET lets you nudge all captions earlier (negative) or later (positive).
"""
import datetime
import shutil
import threading
import traceback
import uuid
import webbrowser

from flask import Flask, jsonify, request, send_file

import difflib
import os
import random
import re
import time

import numpy as np
from PIL import ImageFont          # installed with moviepy

# ====================== SETTINGS ======================
# --- story source ---
USE_OLLAMA = True          # True = generate the story with Ollama, False = use FALLBACK_TEXT
OLLAMA_MODEL = "llama3.2"
STORY_WORDS = 130          # target length (~45s at SPEED 1.3)
STORY_PROMPT = (
    "Write a first-person Reddit 'Am I the asshole?' style story about {topic}. "
    "About {n} words. Start with a strong hook sentence that states the conflict "
    "immediately. Use simple spoken English, short sentences, no emojis, no markdown, no title, "
    "no headings. End with a question asking if the narrator is the asshole, then the sentence "
    "'Let me know in the comments.' Output ONLY the story text."
)
TITLE_PROMPT = (
    "Write ONE short video title (max 10 words, all caps not needed) for this story, "
    "in the style 'AITA for ...?'. Output ONLY the title.\n\nStory:\n{story}"
)

DESC_PROMPT = (
    "Write a short TikTok / YouTube Shorts description for this story: one or two punchy "
    "sentences that end with a question to make people comment, then a blank line, then exactly "
    "5 relevant hashtags (include #aita and #storytime). No emojis. Output ONLY the description."
    "\n\nTitle: {title}\n\nStory:\n{story}"
)
DEFAULT_TOPIC = "a family conflict over money"
FALLBACK_DESC = (
    "My family demanded my life savings for a wedding. Was I wrong to say no? Tell me in the comments.\n\n"
    "#aita #storytime #reddit #family #drama"
)

FALLBACK_TEXT = (
    "My parents just demanded that I give my sister thirty thousand dollars from my house savings "
    "to pay for her dream wedding. I’m a twenty-six-year-old male, and I’ve been working two jobs "
    "for the last four years just to save up for a down payment on my first home. My sister has "
    "always been my parents' favorite. Last weekend, they invited me over for dinner. Out of "
    "nowhere, my dad looked at me and said, 'Since you've been saving up and don't have a family "
    "yet, you're going to pay for your sister's wedding venue.' I was in complete shock. I told "
    "them absolutely not—that money is my life savings for my future. My sister instantly burst "
    "into tears, calling me selfish, while my father started screaming that family comes before "
    "real estate. Now, my entire extended family is spamming my phone, calling me a terrible "
    "brother and threatening to boycott me. Am I the asshole for refusing to pay for her wedding? "
    "Let me know in the comments."
)
FALLBACK_TITLE = "AITA FOR REFUSING TO PAY FOR MY SISTER'S WEDDING?"

# --- files ---
VIDEO_PATH = "input_video.mp4"
AUDIO_PATH = "story_full.wav"
OUTPUT_PATH = "output_final.mp4"
RENDER_PATH = "_render_tmp.mp4"   # intermediate file, deleted after loudness pass

# --- voice (Qwen3-TTS CustomVoice) ---
QWEN_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
VOICE = "ryan"                                # Qwen speaker name, lowercase (must exist in the model)
SPEED = 1.3                                   # applied via ffmpeg atempo (Qwen has no rate param)
PITCH = "-2Hz"                                # unused by Qwen (kept so the rest of the code is untouched)

# --- output quality ---
OUT_W, OUT_H = 1080, 1920
FPS = 30
BITRATE = "8000k"
LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"    # fixes quiet audio

# --- captions ---
CAPTIONS = True
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",   # Linux fallback
]
FONT_SIZE = 130
COLOR = "white"
HIGHLIGHT_COLOR = "yellow"     # every Nth word is highlighted (0 = off)
HIGHLIGHT_EVERY = 0
STROKE_COLOR = "black"
STROKE_WIDTH = 8
UPPERCASE = True
Y_POSITION = 0.58              # 0 = top, 1 = bottom (kept clear of app UI)
MAX_GAP = 0.25                 # keep a word on screen until the next if gap is smaller
WHISPER_MODEL = "small"        # always used: Qwen gives no word timings
CAPTION_OFFSET = 0.0           # seconds. Negative = captions appear earlier (try -0.05 if they feel late)
MIN_WORD_DUR = 0.08            # no caption stays on screen shorter than this

# --- title card ---
TITLE_CARD = True
TITLE_DURATION = 2.5
TITLE_COLOR = "yellow"
TITLE_FONT_SIZE = 100
TITLE_Y = 0.16

# --- YouTube upload ---
YT_CLIENT_SECRETS = "client_secrets.json"   # OAuth "Desktop app" client from Google Cloud Console
YT_TOKEN_FILE = "youtube_token.json"        # created after the first login, so you only sign in once
YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
YT_CATEGORY_ID = "22"                       # 22 = People & Blogs, 24 = Entertainment
YT_DEFAULT_TAGS = ["aita", "storytime", "reddit", "shorts"]
YT_MADE_FOR_KIDS = False
# ======================================================


# ---------- helpers ----------
def clean_display(w):
    return re.sub(r"[.,;:!?…\"“”]+", "", w).strip()


def norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def distribute(words, t0, t1):
    """Spread words over [t0, t1] proportionally to their length."""
    lens = np.array([len(w) + 1 for w in words], dtype=float)
    edges = t0 + (t1 - t0) * np.concatenate([[0], np.cumsum(lens) / lens.sum()])
    return [(words[i], float(edges[i]), float(edges[i + 1])) for i in range(len(words))]


def load_audio_16k(path):
    """Decode ANY audio file to 16 kHz mono float32 with ffmpeg (what Whisper expects).
    Replaces moviepy's to_soundarray(fps=16000), which returns silence for 44.1 kHz clips."""
    import subprocess
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path,
           "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def speech_span(audio, sr=16000, win=0.02):
    """(start, end) in seconds of the audible part of the narration."""
    h = int(sr * win)
    n = len(audio) // h
    if n == 0:
        return 0.0, len(audio) / sr
    rms = np.sqrt((audio[: n * h].reshape(n, h) ** 2).mean(axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    active = np.flatnonzero(db > max(-50.0, db.max() - 40.0))
    if active.size == 0:
        return 0.0, len(audio) / sr
    return active[0] * win, (active[-1] + 1) * win


def asr_is_trustworthy(asr, n_script, total_dur):
    """Whisper must have heard most of the script and covered most of the audio."""
    if not asr:
        return False
    span = asr[-1][2] - asr[0][1]
    return len(asr) >= 0.5 * n_script and span >= 0.7 * total_dur


def spread_over_speech(script_words, audio_path, total_dur):
    """Fallback when Whisper fails: spread the script across the audible span only."""
    t0, t1 = speech_span(load_audio_16k(audio_path))
    t1 = min(t1, total_dur)
    return distribute(script_words, t0, max(t1, t0 + 0.1 * len(script_words)))


def finalize_words(words, total_dur):
    """Monotonic, non-overlapping, clamped to the audio, with CAPTION_OFFSET applied."""
    out, prev = [], 0.0
    for w, s, e in words:
        s = min(max(s + CAPTION_OFFSET, prev), total_dur)
        e = min(max(e + CAPTION_OFFSET, s + MIN_WORD_DUR), total_dur)
        out.append([w, s, e])
        prev = s
    for i in range(len(out) - 1):           # never overlap the next word (same screen position)
        out[i][2] = max(min(out[i][2], out[i + 1][1]), out[i][1] + 0.02)
    return [tuple(x) for x in out]


def fit_font_size(label, font, size, max_w=None):
    """Shrink the font for very long words so they are not cropped at the frame edge."""
    max_w = max_w or int(OUT_W * 0.94)
    f = ImageFont.truetype(font, size)
    w = f.getlength(label) + 2 * STROKE_WIDTH + 40      # +40 = TextClip margin
    return size if w <= max_w else max(30, int(size * max_w / w))


def wrap_text(text, font, size, max_w):
    """Word-boundary wrap measured with the real font (TextClip 'caption' broke words mid-way)."""
    f = ImageFont.truetype(font, size)
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if not cur or f.getlength(t) + 2 * STROKE_WIDTH + 40 <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def align_script_to_asr(script_words, asr_words, total_dur):
    """Show the *script's* words (correct spelling) with Whisper's timings."""
    s_norm = [norm(w) for w in script_words]
    a_norm = [norm(w[0]) for w in asr_words]
    sm = difflib.SequenceMatcher(None, s_norm, a_norm, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out.append((script_words[i1 + k], asr_words[j1 + k][1], asr_words[j1 + k][2]))
        elif tag == "replace":
            n = i2 - i1
            t0, t1 = asr_words[j1][1], asr_words[j2 - 1][2]
            if t1 - t0 < 0.14 * n:            # span too short for that many words -> borrow the gaps
                t0 = out[-1][2] if out else 0.0
                t1 = asr_words[j2][1] if j2 < len(asr_words) else total_dur
                t1 = max(t1, t0 + 0.14 * n)
            out += distribute(script_words[i1:i2], t0, t1)
        elif tag == "delete":                  # script words Whisper did NOT hear
            t0 = asr_words[j1 - 1][2] if j1 > 0 else 0.0
            t1 = asr_words[j1][1] if j1 < len(asr_words) else total_dur
            t1 = max(t1, t0 + 0.12 * (i2 - i1))
            out += distribute(script_words[i1:i2], t0, t1)
        # "insert": extra words Whisper heard that are not in the script -> ignore
    return out


# ---------- step 0: story via Ollama ----------
def _clean_llm_text(t):
    t = t.strip().strip('"“”')
    t = re.sub(r"[*_#`]+", "", t)                              # markdown
    t = re.sub(r"^(title|story)\s*:\s*.*?\n", "", t, flags=re.I)  # stray "Title:" line
    t = re.sub(r"\s*\n+\s*", " ", t)                           # single paragraph
    return t.strip()


def generate_story(topic=DEFAULT_TOPIC):
    """Returns (text, title). Falls back to the built-in story if Ollama is unavailable."""
    if not USE_OLLAMA:
        return FALLBACK_TEXT, FALLBACK_TITLE
    try:
        import ollama

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": STORY_PROMPT.format(n=STORY_WORDS, topic=topic)}],
        )
        story = _clean_llm_text(response["message"]["content"])
        if len(story.split()) < 40:
            raise ValueError("story too short")

        t = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": TITLE_PROMPT.format(story=story)}],
        )
        title = _clean_llm_text(t["message"]["content"]).upper()
        if not title or len(title.split()) > 14:
            title = FALLBACK_TITLE
        print(f"ollama story ({len(story.split())} words): {title}")
        return story, title
    except Exception as e:  # ollama not installed / not running / model missing
        print(f"ollama failed ({e}); using fallback story")
        return FALLBACK_TEXT, FALLBACK_TITLE


def generate_description(story, title):
    if not USE_OLLAMA:
        return FALLBACK_DESC
    try:
        import ollama

        r = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": DESC_PROMPT.format(title=title, story=story)}],
        )
        desc = re.sub(r"[*_`]+", "", r["message"]["content"]).strip().strip('"“”')
        return desc if len(desc) > 20 else FALLBACK_DESC
    except Exception as e:
        print(f"ollama description failed ({e}); using fallback")
        return FALLBACK_DESC


# ---------- step 1: narration ----------
_QWEN_MODEL = None  # lazy singleton: loaded once, kept in RAM for the whole session


def _load_qwen():
    global _QWEN_MODEL
    if _QWEN_MODEL is None:
        import torch
        from qwen_tts import Qwen3TTSModel

        print(f"loading {QWEN_TTS_MODEL} on CPU (first run downloads the weights)…")
        _QWEN_MODEL = Qwen3TTSModel.from_pretrained(
            QWEN_TTS_MODEL,
            device_map="cpu", dtype=torch.float32, attn_implementation="sdpa",
        )
    return _QWEN_MODEL


def generate_audio(text):
    """Narrate with Qwen3-TTS CustomVoice. Writes AUDIO_PATH (wav).
    Returns [] word timings (Qwen gives none) so captions always use Whisper."""
    import subprocess
    import time as _time

    import imageio_ffmpeg
    import soundfile as sf

    model = _load_qwen()
    t = _time.time()
    speaker = VOICE.strip().lower()           # Qwen speakers are lowercase
    try:
        wavs, sr = model.generate_custom_voice(text=text, language="English", speaker=speaker)
    except Exception as e:
        if speaker == "ryan":
            raise
        print(f"qwen speaker '{speaker}' failed ({e}); retrying with 'ryan'")
        wavs, sr = model.generate_custom_voice(text=text, language="English", speaker="ryan")
    raw_path = os.path.splitext(AUDIO_PATH)[0] + "_raw.wav"
    sf.write(raw_path, wavs[0], sr)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if abs(SPEED - 1.0) > 0.001:        # Qwen has no speed param -> ffmpeg atempo
        subprocess.run([ffmpeg, "-y", "-i", raw_path, "-filter:a", f"atempo={SPEED}",
                        "-c:a", "pcm_s16le", AUDIO_PATH], check=True)
        os.remove(raw_path)
    else:
        shutil.move(raw_path, AUDIO_PATH)

    dur = len(wavs[0]) / sr
    rt = _time.time() - t
    print(f"saved {AUDIO_PATH} ({dur:.1f}s audio, took {rt:.1f}s, {dur / max(rt, 1e-9):.2f}x realtime)")
    return []


# ---------- step 2: word timings ----------
_WHISPER_CACHE = {}


def transcribe_words(audio_path):
    """Whisper word timings. Audio is decoded with ffmpeg (NOT moviepy.to_soundarray)."""
    from faster_whisper import WhisperModel

    audio = load_audio_16k(audio_path)
    if audio.size == 0 or float(np.abs(audio).max()) < 1e-3:
        raise RuntimeError("decoded narration is silent - check AUDIO_PATH / ffmpeg")
    if WHISPER_MODEL not in _WHISPER_CACHE:
        _WHISPER_CACHE[WHISPER_MODEL] = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segs, _ = _WHISPER_CACHE[WHISPER_MODEL].transcribe(
        audio, language="en", word_timestamps=True,
        condition_on_previous_text=False, vad_filter=False)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in s.words if w.word.strip()]


def get_caption_words(text, edge_words, audio_dur):
    script_words = [w for w in (clean_display(x) for x in text.split()) if w]
    if len(edge_words) >= 0.8 * len(script_words):
        words = [(clean_display(t), s, e) for t, s, e in edge_words if clean_display(t)]
        print("captions: using TTS word timings")
    else:
        try:
            asr = transcribe_words(AUDIO_PATH)
        except Exception as e:
            print(f"captions: Whisper failed ({e})")
            asr = []
        if asr_is_trustworthy(asr, len(script_words), audio_dur):
            print(f"captions: Whisper heard {len(asr)}/{len(script_words)} words "
                  f"({asr[0][1]:.2f}s-{asr[-1][2]:.2f}s of {audio_dur:.2f}s), aligning to script")
            words = align_script_to_asr(script_words, asr, audio_dur)
        else:
            print("captions: Whisper output unusable, spreading script over the speech span")
            words = spread_over_speech(script_words, AUDIO_PATH, audio_dur)
    return finalize_words(words, audio_dur)


# ---------- step 3: video + captions ----------
def pick_font():
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return f
    raise FileNotFoundError("No font from FONT_CANDIDATES found. Set a valid .ttf path.")


def to_vertical(clip):
    """Scale + center-crop to OUT_W x OUT_H (9:16)."""
    scale = max(OUT_W / clip.w, OUT_H / clip.h)
    clip = clip.resized(scale)
    return clip.cropped(x_center=clip.w / 2, y_center=clip.h / 2, width=OUT_W, height=OUT_H)


def build_video(text, title, edge_words):
    from moviepy import (AudioFileClip, CompositeVideoClip, TextClip,
                         VideoFileClip, afx, vfx)

    video = to_vertical(VideoFileClip(VIDEO_PATH))
    audio = AudioFileClip(AUDIO_PATH)

    # video ends exactly when the audio ends (random start so videos don't all look the same)
    if video.duration >= audio.duration:
        start = random.uniform(0, video.duration - audio.duration)
        base = video.subclipped(start, start + audio.duration)
    else:
        base = video.with_effects([vfx.Loop(duration=audio.duration)])
    audio = audio.with_effects([afx.AudioFadeOut(0.3)])
    base = base.with_audio(audio)

    font = pick_font()
    layers = [base]

    if TITLE_CARD and title:
        card = TextClip(
            font=font,
            text=wrap_text(title, font, TITLE_FONT_SIZE, int(OUT_W * 0.88)),
            font_size=TITLE_FONT_SIZE,
            color=TITLE_COLOR,
            stroke_color=STROKE_COLOR,
            stroke_width=STROKE_WIDTH,
            method="label",
            text_align="center",
            margin=(20, 20),
        )
        layers.append(
            card.with_start(0)
            .with_duration(min(TITLE_DURATION, audio.duration))
            .with_position(("center", TITLE_Y), relative=True)
        )

    if CAPTIONS:
        words = get_caption_words(text, edge_words, audio.duration)
        for i, (word, start, end) in enumerate(words):
            if i + 1 < len(words) and words[i + 1][1] - end < MAX_GAP:
                end = words[i + 1][1]
            end = min(end, audio.duration)
            if end <= start:
                continue
            color = HIGHLIGHT_COLOR if HIGHLIGHT_EVERY and i % HIGHLIGHT_EVERY == 0 else COLOR
            label = word.upper() if UPPERCASE else word
            txt = TextClip(
                font=font,
                text=label,
                font_size=fit_font_size(label, font, FONT_SIZE),
                color=color,
                stroke_color=STROKE_COLOR,
                stroke_width=STROKE_WIDTH,
                margin=(20, 20),
            )
            layers.append(
                txt.with_start(start)
                .with_duration(end - start)
                .with_position(("center", Y_POSITION), relative=True)
            )

    final = CompositeVideoClip(layers, size=(OUT_W, OUT_H))
    final.write_videofile(
        RENDER_PATH,
        codec="libx264",
        audio_codec="aac",
        fps=FPS,
        preset="medium",
        bitrate=BITRATE,
        threads=8,
        ffmpeg_params=["-crf", "18"],
    )
    final.close()
    base.close()
    video.close()
    audio.close()
    normalize_loudness(RENDER_PATH, OUTPUT_PATH)


def normalize_loudness(src, dst):
    """Second pass: copy the video untouched, re-encode audio with loudnorm."""
    import subprocess
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-i", src, "-c:v", "copy", "-af", LOUDNORM,
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", dst]
    subprocess.run(cmd, check=True)
    os.remove(src)


def run_pipeline(video_path, out_path, topic=DEFAULT_TOPIC, voice=None, speed=None,
                 story_words=None, story_text="", title="", style=None, progress=print):
    """Whole job for the website. Returns dict(story, title, description, output)."""
    global VIDEO_PATH, AUDIO_PATH, OUTPUT_PATH, RENDER_PATH, VOICE, SPEED, STORY_WORDS
    global FONT_SIZE, COLOR, HIGHLIGHT_COLOR, HIGHLIGHT_EVERY, STROKE_COLOR, STROKE_WIDTH
    global UPPERCASE, Y_POSITION, MAX_GAP, WHISPER_MODEL, PITCH, TITLE_CARD, TITLE_COLOR
    if style:
        FONT_SIZE, COLOR = style["font_size"], style["color"]
        HIGHLIGHT_COLOR, HIGHLIGHT_EVERY = style["highlight_color"], style["highlight_every"]
        STROKE_COLOR, STROKE_WIDTH = style["stroke_color"], style["stroke_width"]
        UPPERCASE, Y_POSITION = style["uppercase"], style["y_position"]
        MAX_GAP, WHISPER_MODEL = style["max_gap"], style["whisper_model"]
        PITCH = f"{style['pitch_hz']:+d}Hz"
        TITLE_CARD, TITLE_COLOR = style["title_card"], style["title_color"]
    VIDEO_PATH, OUTPUT_PATH = video_path, out_path
    base = os.path.splitext(out_path)[0]
    AUDIO_PATH, RENDER_PATH = base + "_voice.wav", base + "_tmp.mp4"
    if voice:
        VOICE = voice
    if speed:
        SPEED = float(speed)
    if story_words:
        STORY_WORDS = int(story_words)

    if story_text.strip():
        story = _clean_llm_text(story_text)
        title = title.strip().upper() or FALLBACK_TITLE
    else:
        progress("Writing the story with Ollama…")
        story, title = generate_story(topic or DEFAULT_TOPIC)
    progress("Writing description and hashtags…")
    description = generate_description(story, title)

    progress("Recording the narration…")
    edge_words = generate_audio(story)
    progress("Rendering video with captions (this takes a few minutes)…")
    build_video(story, title, edge_words)
    try:
        os.remove(AUDIO_PATH)
    except OSError:
        pass
    return {"story": story, "title": title, "description": description, "output": out_path}


# ====================== WEBSITE ======================
BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "web_jobs")
os.makedirs(WORK, exist_ok=True)
OUTPUT_DIR = os.path.join(BASE, "output")      # every batch gets its own sub-folder in here
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_VIDEOS = 50

HEX = re.compile(r"^#[0-9a-fA-F]{6}$")

# used when "AI picks topics" is on and Ollama is off / returns too few topics
SEED_TOPICS = [
    "a sister who wants me to pay for her wedding",
    "a roommate who ate my food and then billed me for rent",
    "parents who gave my inheritance to my brother",
    "a coworker who took credit for my project",
    "my mother-in-law who rearranged my whole kitchen",
    "a friend who asked me to lend her my savings",
    "a brother who wants my house as his wedding venue",
    "my dad who sold my car without asking",
    "a neighbor who reported my backyard party",
    "an aunt who demanded I babysit for free every weekend",
    "my boyfriend's family who expect me to pay for their vacation",
    "a cousin who invited himself to live in my apartment",
    "my best friend who copied my wedding plans",
    "a stepmother who wants my college fund for her kids",
    "my boss who made me cancel my own birthday",
]
TOPICS_PROMPT = (
    "Give me {n} different, dramatic premises for first-person Reddit 'Am I the asshole?' "
    "stories. Mix relationships (family, roommates, weddings, inheritance, coworkers, friends, "
    "neighbors, in-laws, money). Each premise is one line, under 15 words, no numbering, no "
    "quotes, no extra text. Output ONLY the {n} lines."
)


def parse_style(f):
    """Read + validate the caption-style fields coming from the website."""
    def num(key, default, lo, hi, cast=float):
        try:
            return max(lo, min(hi, cast(f.get(key, default))))
        except (TypeError, ValueError):
            return default

    def col(key, default):
        v = f.get(key, default)
        return v if HEX.match(v or "") else default

    model = f.get("whisper_model", "small")
    return {
        "font_size": num("font_size", 130, 40, 300, int),
        "color": col("color", "#ffffff"),
        "highlight_color": col("highlight_color", "#ffff00"),
        "highlight_every": num("highlight_every", 0, 0, 20, int),
        "stroke_color": col("stroke_color", "#000000"),
        "stroke_width": num("stroke_width", 8, 0, 20, int),
        "uppercase": "uppercase" in f,
        "y_position": num("y_position", 0.58, 0.05, 0.9),
        "max_gap": num("max_gap", 0.25, 0.0, 1.0),
        "whisper_model": model if model in ("tiny", "base", "small", "medium") else "small",
        "pitch_hz": num("pitch_hz", -2, -50, 50, int),
        "title_card": "title_card" in f,
        "title_color": col("title_color", "#ffff00"),
    }


# ---------- topics ----------
def parse_topic_list(text, n):
    """One topic per line (blank lines and # comments ignored). Cycles if n > lines."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
    if not lines:
        return [""] * n
    return [lines[i % len(lines)] for i in range(n)]


def ai_topics(n):
    """Ask Ollama for n different story premises; top up from SEED_TOPICS if it gives fewer."""
    out = []
    if USE_OLLAMA:
        try:
            import ollama

            r = ollama.chat(model=OLLAMA_MODEL,
                            messages=[{"role": "user", "content": TOPICS_PROMPT.format(n=n)}])
            for line in r["message"]["content"].splitlines():
                line = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip().strip('"“”*')
                if 8 <= len(line) <= 140 and not line.lower().startswith(("here", "sure", "okay")):
                    out.append(line)
        except Exception as e:
            print(f"ollama topics failed ({e}); using seed topics")
    out = out[:n]
    pool = [t for t in SEED_TOPICS if t not in out]
    random.shuffle(pool)
    while len(out) < n:
        out.append(pool.pop() if pool else random.choice(SEED_TOPICS))
    return out


def resolve_topics(form, n):
    mode = form["topic_mode"]
    if mode == "list":
        return parse_topic_list(form["topics"], n)
    if mode == "ai":
        return ai_topics(n)
    return [form["topic"]] * n


def save_outputs(rendered, result, style, form, topic, folder, index):
    """Move the video into the batch folder and write a matching .txt (title, description, story)."""
    slug = re.sub(r"[^a-z0-9]+", "-", result["title"].lower()).strip("-")[:50] or "video"
    stem = os.path.join(folder, f"{index:02d}_{slug}")
    shutil.move(rendered, stem + ".mp4")
    with open(stem + ".txt", "w", encoding="utf-8") as fh:
        fh.write(f"TITLE\n{result['title']}\n\nDESCRIPTION\n{result['description']}\n\n"
                 f"STORY\n{result['story']}\n\n---\nSETTINGS\n"
                 f"voice={form['voice']} speed={form['speed']} topic={topic or '(default)'}\n"
                 + " ".join(f"{k}={v}" for k, v in style.items()) + "\n")
    return stem + ".mp4"


# ====================== YOUTUBE ======================
YT_AUTH_LOCK = threading.Lock()      # only one sign-in / token refresh at a time
YT_UPLOAD_LOCK = threading.Lock()    # uploads go one after another
YT_LOGIN = {"state": "idle", "error": ""}     # idle | running | done | error
YT_PRIVACY = ("private", "unlisted", "public")


def _yt_path(p):
    return p if os.path.isabs(p) else os.path.join(BASE, p)


def youtube_ready():
    return {"has_secrets": os.path.exists(_yt_path(YT_CLIENT_SECRETS)),
            "logged_in": os.path.exists(_yt_path(YT_TOKEN_FILE))}


def get_youtube_service():
    """Authenticated YouTube API client. Signs in through the browser only the first time;
    afterwards the saved token (YT_TOKEN_FILE) is reused and refreshed automatically."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    with YT_AUTH_LOCK:
        creds, token_path = None, _yt_path(YT_TOKEN_FILE)
        if os.path.exists(token_path):
            try:
                creds = Credentials.from_authorized_user_file(token_path, YT_SCOPES)
            except Exception:
                creds = None
        if creds and not creds.valid:
            try:
                if not creds.refresh_token:
                    raise ValueError("no refresh token")
                creds.refresh(Request())
            except Exception:
                creds = None                                  # expired / revoked -> sign in again
        if not creds:
            secrets = _yt_path(YT_CLIENT_SECRETS)
            if not os.path.exists(secrets):
                raise FileNotFoundError(
                    f"{YT_CLIENT_SECRETS} not found next to the script. Create an OAuth 'Desktop app' client "
                    "in Google Cloud Console (YouTube Data API v3) and save the JSON with that name.")
            flow = InstalledAppFlow.from_client_secrets_file(secrets, YT_SCOPES)
            creds = flow.run_local_server(port=0, timeout_seconds=300)
        with open(token_path, "w", encoding="utf-8") as fh:
            fh.write(creds.to_json())
        try:
            os.chmod(token_path, 0o600)
        except OSError:
            pass
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_to_youtube(path, title, description, privacy="private", progress=None):
    """Resumable upload with retries. Returns the new video id."""
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    privacy = privacy if privacy in YT_PRIVACY else "private"
    title = re.sub(r"[<>]", "", title).strip() or "Story"
    if len(title) > 100:
        title = title[:97].rstrip() + "..."
    description = re.sub(r"[<>]", "", description).strip()
    if "#shorts" not in (title + description).lower():
        description += "\n#Shorts"                            # lets YouTube file it under Shorts
    description = description[:4900]
    tags, seen = [], set()
    for t in re.findall(r"#(\w+)", description) + YT_DEFAULT_TAGS:
        if t.lower() not in seen:
            seen.add(t.lower())
            tags.append(t)

    youtube = get_youtube_service()
    body = {
        "snippet": {"title": title, "description": description, "tags": tags[:15],
                    "categoryId": YT_CATEGORY_ID},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": YT_MADE_FOR_KIDS},
    }
    media = MediaFileUpload(path, mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    try:
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
        response, retries = None, 0
        while response is None:
            try:
                status, response = request.next_chunk()
                retries = 0
                if status and progress:
                    progress(int(status.progress() * 100))
            except HttpError as e:
                msg = str(e)
                if "quotaExceeded" in msg or "uploadLimitExceeded" in msg:
                    raise RuntimeError("YouTube upload limit / daily quota reached. Try again tomorrow.") from e
                if e.resp.status in (500, 502, 503, 504) and retries < 5:
                    retries += 1
                    time.sleep(2 ** retries)
                    continue
                raise
            except OSError:                                   # network hiccup -> resume the same upload
                if retries >= 5:
                    raise
                retries += 1
                time.sleep(2 ** retries)
        if progress:
            progress(100)
        return response["id"]
    finally:
        try:
            media.stream().close()                            # release the file (matters on Windows)
        except Exception:
            pass


def start_youtube_upload(item, privacy):
    """Upload one finished video in a background thread. Progress lives in item['yt']."""
    if (item.get("yt") or {}).get("state") in ("uploading", "done"):
        return False
    privacy = privacy if privacy in YT_PRIVACY else "private"
    yt = item["yt"] = {"state": "uploading", "progress": 0, "privacy": privacy}

    def run():
        try:
            with YT_UPLOAD_LOCK:
                vid = upload_to_youtube(item["file"], item["title"], item["description"], privacy,
                                        progress=lambda p: yt.update(progress=p))
            item["yt"] = {"state": "done", "id": vid, "privacy": privacy,
                          "url": f"https://youtube.com/shorts/{vid}"}
            print(f"youtube: uploaded {item['file']} -> {item['yt']['url']} ({privacy})")
        except Exception as e:
            traceback.print_exc()
            item["yt"] = {"state": "error", "error": str(e)}

    threading.Thread(target=run, daemon=True).start()
    return True


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 ** 3   # 4 GB upload cap

JOBS = {}                     # id -> job dict (see worker)
RUN_LOCK = threading.Lock()   # the renderer uses module globals, so one batch at a time

VOICES = [
    ("ryan", "Ryan (male, US)"),
    ("aiden", "Aiden (male, US)"),
    ("dylan", "Dylan (male, US)"),
    ("eric", "Eric (male, US)"),
    ("ono_anna", "Ono Anna (female)"),
    ("serena", "Serena (female)"),
    ("sohee", "Sohee (female)"),
    ("vivian", "Vivian (female, US)"),
    ("uncle_fu", "Uncle Fu (male)"),
]


def worker(job_id, clips, form):
    """Makes form['count'] videos one after another; each gets its own .mp4 + .txt."""
    job = JOBS[job_id]
    try:
        job["message"] = "Waiting for the previous batch to finish…" if RUN_LOCK.locked() else "Starting…"
        with RUN_LOCK:
            n = form["count"]
            if form["story"].strip():                       # own story => single video
                n, topics = 1, [form["topic"]]
            else:
                job["message"] = "Choosing topics…"
                topics = resolve_topics(form, n)
            job["total"] = n
            job["items"] = [{"i": k + 1, "topic": t or DEFAULT_TOPIC, "state": "waiting"}
                            for k, t in enumerate(topics)]
            folder = os.path.join(OUTPUT_DIR, datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"))
            os.makedirs(folder, exist_ok=True)
            job["folder"] = folder

            for k, item in enumerate(job["items"]):
                if job.get("cancel"):
                    for rest in job["items"][k:]:
                        rest["state"] = "skipped"
                    break
                item["state"] = "running"

                def progress(msg, k=k):
                    job["message"] = f"Video {k + 1}/{n}: {msg}"

                try:
                    out = os.path.join(WORK, f"{job_id}_{k + 1}.mp4")
                    res = run_pipeline(
                        random.choice(clips), out, topic=item["topic"],
                        voice=form["voice"], speed=form["speed"], story_words=form["length"],
                        story_text=form["story"], title=form["title"],
                        style=form["style"], progress=progress,
                    )
                    saved = save_outputs(out, res, form["style"], form, item["topic"], folder, k + 1)
                    item.update(state="done", title=res["title"], description=res["description"],
                                story=res["story"], saved=saved, file=saved)
                    if form["yt_auto"]:
                        start_youtube_upload(item, form["yt_privacy"])
                except Exception as e:                      # one failure must not stop the batch
                    traceback.print_exc()
                    item.update(state="error", error=str(e))
        job.update(status="done", message="Stopped" if job.get("cancel") else "All done")
    except Exception as e:
        traceback.print_exc()
        job.update(status="error", message="Failed", error=str(e))
    finally:
        for c in clips:
            try:
                os.remove(c)
            except OSError:
                pass


@app.get("/")
def index():
    options = "".join(f'<option value="{v}">{n}</option>' for v, n in VOICES)
    return PAGE.replace("{{VOICES}}", options)


@app.post("/generate")
def generate():
    files = [f for f in request.files.getlist("video") if f and f.filename]
    if not files:
        return jsonify(error="Please choose at least one video file."), 400
    job_id = uuid.uuid4().hex[:10]
    clips = []
    for n, f in enumerate(files):
        ext = os.path.splitext(f.filename)[1].lower() or ".mp4"
        if ext not in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
            return jsonify(error=f"Unsupported video type: {f.filename}"), 400
        path = os.path.join(WORK, f"{job_id}_in{n}{ext}")
        f.save(path)
        clips.append(path)

    try:
        count = max(1, min(MAX_VIDEOS, int(float(request.form.get("count", "1")))))
    except ValueError:
        count = 1
    try:
        speed = str(max(0.5, min(2.0, float(request.form.get("speed", "1.3") or 1.3))))
    except ValueError:
        speed = "1.3"
    mode = request.form.get("topic_mode", "single")
    form = {
        "count": count,
        "topic_mode": mode if mode in ("single", "list", "ai") else "single",
        "topic": request.form.get("topic", "").strip(),
        "topics": request.form.get("topics", ""),
        "voice": request.form.get("voice", "ryan"),
        "speed": speed,
        "length": request.form.get("length", "130"),
        "story": request.form.get("story", ""),
        "title": request.form.get("title", ""),
        "style": parse_style(request.form),
        "yt_auto": "yt_auto" in request.form,
        "yt_privacy": request.form.get("yt_privacy", "private") if request.form.get("yt_privacy") in YT_PRIVACY else "private",
    }
    JOBS[job_id] = {"status": "running", "message": "Queued…", "total": count, "folder": "",
                    "items": [], "error": None, "cancel": False}
    threading.Thread(target=worker, args=(job_id, clips, form), daemon=True).start()
    return jsonify(id=job_id)


@app.get("/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="Unknown job"), 404
    items = [{k: v for k, v in it.items() if k != "file"} for it in job["items"]]
    return jsonify({**{k: job[k] for k in ("status", "message", "total", "folder", "error")}, "items": items})


@app.post("/cancel/<job_id>")
def cancel(job_id):
    if job_id in JOBS:
        JOBS[job_id]["cancel"] = True      # the video being rendered finishes, the rest are skipped
    return jsonify(ok=True)


@app.get("/video/<job_id>/<int:i>")
def video(job_id, i):
    items = JOBS.get(job_id, {}).get("items", [])
    path = items[i - 1].get("file", "") if 0 < i <= len(items) else ""
    if not path or not os.path.exists(path):
        return "Not found", 404
    return send_file(path, mimetype="video/mp4", as_attachment=request.args.get("dl") == "1",
                     download_name=os.path.basename(path))


@app.post("/open-folder/<job_id>")
def open_folder(job_id):
    target = JOBS.get(job_id, {}).get("folder") or OUTPUT_DIR
    try:
        if hasattr(os, "startfile"):
            os.startfile(target)          # Windows
        else:
            import subprocess
            subprocess.Popen(["open" if os.uname().sysname == "Darwin" else "xdg-open", target])
    except Exception:
        pass
    return jsonify(path=target)


@app.get("/youtube/status")
def youtube_status():
    return jsonify(**youtube_ready(), login=YT_LOGIN["state"], error=YT_LOGIN["error"])


@app.post("/youtube/login")
def youtube_login():
    if YT_LOGIN["state"] == "running":
        return jsonify(ok=True)
    YT_LOGIN.update(state="running", error="")

    def run():
        try:
            get_youtube_service()
            YT_LOGIN.update(state="done")
        except Exception as e:
            traceback.print_exc()
            YT_LOGIN.update(state="error", error=str(e))

    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True)


@app.post("/youtube/upload/<job_id>/<int:i>")
def youtube_upload(job_id, i):
    items = JOBS.get(job_id, {}).get("items", [])
    item = items[i - 1] if 0 < i <= len(items) else None
    if not item or item.get("state") != "done" or not os.path.exists(item.get("file", "")):
        return jsonify(error="That video is not available."), 404
    if not start_youtube_upload(item, request.form.get("privacy", "private")):
        return jsonify(error="Already uploading or uploaded."), 409
    return jsonify(ok=True)


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Story Video Maker</title>
<style>
  :root{--bg:#0f1115;--card:#171a21;--line:#262b36;--text:#e8eaf0;--mute:#8d95a6;--acc:#ffcf3f;--acc2:#ff7a45}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);
    font:16px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
  .wrap{max-width:1100px;margin:0 auto;padding:32px 16px 64px}
  h1{font-size:28px;margin:0 0 4px} .sub{color:var(--mute);margin:0 0 28px}
  .grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;align-items:start}
  @media(max-width:860px){.grid{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px}
  label{display:block;font-size:13px;color:var(--mute);margin:14px 0 6px}
  label:first-child{margin-top:0}
  input[type=text],select,textarea{width:100%;background:#0f1218;color:var(--text);border:1px solid var(--line);
    border-radius:9px;padding:10px 12px;font:inherit}
  textarea{min-height:90px;resize:vertical}
  input:focus,select:focus,textarea:focus{outline:2px solid var(--acc);outline-offset:0}
  .drop{border:2px dashed var(--line);border-radius:12px;padding:26px;text-align:center;color:var(--mute);cursor:pointer}
  .drop.has{border-color:var(--acc);color:var(--text)}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
  button{font:inherit;cursor:pointer;border:0;border-radius:10px}
  .go{width:100%;margin-top:20px;padding:13px;background:linear-gradient(90deg,var(--acc),var(--acc2));
    color:#1a1200;font-weight:700}
  .go:disabled{opacity:.5;cursor:wait}
  .stop{width:100%;margin-top:10px;padding:10px;background:#3a1f22;color:#ffb4b4;display:none}
  .mini{background:#232837;color:var(--text);padding:5px 10px;font-size:12px}
  details{margin-top:14px} summary{cursor:pointer;color:var(--mute);font-size:14px}
  .row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}
  input[type=number]{width:100%;background:#0f1218;color:var(--text);border:1px solid var(--line);border-radius:9px;padding:10px 12px;font:inherit}
  input[type=color]{width:100%;height:42px;background:#0f1218;border:1px solid var(--line);border-radius:9px;padding:3px}
  input[type=range]{width:100%;margin-top:10px;accent-color:var(--acc)}
  label.chk{display:flex;gap:8px;align-items:center;color:var(--text);font-size:14px}
  .prev{display:flex;gap:16px;margin-top:12px} .grow{flex:1;min-width:0}
  .phone{position:relative;flex:none;width:135px;height:240px;border-radius:12px;overflow:hidden;
    background:linear-gradient(160deg,#2b6b3a,#c0561b 55%,#f2b705)}
  .phone span{position:absolute;left:0;right:0;text-align:center;font-weight:800;font-family:Arial Black,Arial,sans-serif;
    paint-order:stroke fill;line-height:1}
  @media(max-width:520px){.prev{flex-direction:column}.row3{grid-template-columns:1fr}}
  .batch{border:1px solid var(--line);border-radius:12px;padding:14px;margin:16px 0 0;background:#13161d}
  .batch h4{margin:0 0 4px;font-size:14px} .hint{font-size:12px;color:var(--mute);margin:6px 0 0}
  .hide{display:none}
  .saved{font-size:13px;color:var(--mute);word-break:break-all;margin:0 0 14px}
  .vid{border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:16px;background:#13161d}
  .vid h2{font-size:15px;margin:0 0 10px} .vid h2 small{color:var(--mute);font-weight:400}
  .out h3{margin:0 0 6px;font-size:13px;color:var(--mute);font-weight:600;display:flex;justify-content:space-between;align-items:center}
  .box{background:#0f1218;border:1px solid var(--line);border-radius:9px;padding:10px 12px;white-space:pre-wrap;margin-bottom:14px}
  video{width:100%;max-height:420px;border-radius:12px;background:#000;margin-bottom:10px}
  .status{color:var(--mute)} .err{color:#ff6b6b}
  .bar{height:6px;background:var(--line);border-radius:6px;overflow:hidden;margin:8px 0 12px}
  .bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,var(--acc),var(--acc2));transition:width .4s}
  .spin{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--acc);
    border-radius:50%;animation:s 1s linear infinite;vertical-align:-2px;margin-right:8px}
  @keyframes s{to{transform:rotate(360deg)}}
  .yt{margin:0 0 14px} .yt .row{grid-template-columns:1fr auto;align-items:center} .yt select{padding:7px 10px}
  .yt p{margin:0;font-size:14px;word-break:break-all} .ok{color:#6fdc8c} .ok a{color:#8fd0ff}
  .ytbtn{background:#c4302b;color:#fff;padding:9px 14px;font-size:14px}
  a.dl{display:block;text-align:center;padding:10px;background:#232837;color:var(--text);border-radius:10px;text-decoration:none;margin-bottom:12px}
</style></head><body><div class="wrap">
<h1>Story Video Maker</h1>
<p class="sub">Upload background clips. It writes stories, titles and descriptions, narrates them, and adds captions. Make one video or a whole batch.</p>
<div class="grid">
  <form class="card" id="form">
    <label>Background video(s) (gameplay, 9:16 works best). Several clips = one is picked at random per video.</label>
    <div class="drop" id="drop">Click or drop video(s) here</div>
    <input type="file" id="file" name="video" accept="video/*" multiple hidden>

    <div class="batch">
      <h4>How many videos?</h4>
      <div class="row">
        <div><input type="number" name="count" id="count" value="1" min="1" max="50"></div>
        <div><select name="topic_mode" id="mode">
          <option value="single">Same topic for all</option>
          <option value="list">My topic list</option>
          <option value="ai">AI picks different topics</option>
        </select></div>
      </div>
      <div id="m_single"><label>Story topic (optional)</label>
        <input type="text" name="topic" placeholder="a family conflict over money"></div>
      <div id="m_list" class="hide"><label>Topics, one per line</label>
        <textarea name="topics" id="topics" placeholder="a sister who wants me to pay for her wedding&#10;a roommate who ate my food&#10;..."></textarea>
        <button type="button" class="mini" id="loadtxt" style="margin-top:8px">Load from .txt file</button>
        <input type="file" id="txtfile" accept=".txt,text/plain" hidden>
        <p class="hint">Each line = one video (count follows the lines; if you ask for more, topics repeat with new stories). Lines starting with # are ignored.</p></div>
      <p class="hint hide" id="m_ai">Ollama invents a different story premise for every video.</p>
      <p class="hint">Every video is saved as its own .mp4 + .txt. A video takes a few minutes to render.</p>
    </div>

    <div class="row">
      <div><label>Voice</label><select name="voice">{{VOICES}}</select></div>
      <div><label>Narration speed (0.5 – 2.0)</label>
        <input type="number" name="speed" value="1.3" min="0.5" max="2" step="0.05"></div>
    </div>
    <label>Story length</label>
    <select name="length"><option value="90">Short (~30s)</option><option value="130" selected>Medium (~45s)</option><option value="190">Long (~65s)</option></select>

    <details open><summary>Caption style</summary>
      <div class="prev"><div class="phone" id="phone"><span id="sample">SAMPLE</span></div>
        <div class="grow">
          <div class="row">
            <div><label>Font size</label><input type="number" name="font_size" value="130" min="40" max="300"></div>
            <div><label>Vertical position</label><input type="range" name="y_position" min="0.1" max="0.9" step="0.01" value="0.58"></div>
          </div>
          <div class="row3">
            <div><label>Text color</label><input type="color" name="color" value="#ffffff"></div>
            <div><label>Outline color</label><input type="color" name="stroke_color" value="#000000"></div>
            <div><label>Outline width</label><input type="number" name="stroke_width" value="8" min="0" max="20"></div>
          </div>
          <div class="row3">
            <div><label>Highlight color</label><input type="color" name="highlight_color" value="#ffff00"></div>
            <div><label>Highlight every Nth word (0 = off)</label><input type="number" name="highlight_every" value="0" min="0" max="20"></div>
            <div><label>Keep word until next (sec)</label><input type="number" name="max_gap" value="0.25" min="0" max="1" step="0.05"></div>
          </div>
          <label class="chk"><input type="checkbox" name="uppercase" checked> UPPERCASE captions</label>
          <div class="row3">
            <div><label>Voice pitch (Hz)</label><input type="number" name="pitch_hz" value="-2" min="-50" max="50"></div>
            <div><label>Title card color</label><input type="color" name="title_color" value="#ffff00"></div>
            <div><label>&nbsp;</label><label class="chk"><input type="checkbox" name="title_card" checked> Title card (2.5s)</label></div>
          </div>
          <label>Whisper model (used for caption timings)</label>
          <select name="whisper_model"><option>tiny</option><option>base</option><option selected>small</option><option>medium</option></select>
        </div>
      </div>
    </details>

    <details><summary>Use my own story instead (makes 1 video)</summary>
      <label>Title</label><input type="text" name="title" placeholder="AITA FOR ...?">
      <label>Story text</label><textarea name="story" placeholder="Leave empty to generate with Ollama"></textarea>
    </details>
    <details><summary>YouTube upload</summary>
      <p class="hint" id="yt_state">Checking…</p>
      <div class="row">
        <div><label>Privacy</label><select name="yt_privacy" id="yt_privacy">
          <option value="private" selected>Private</option><option value="unlisted">Unlisted</option><option value="public">Public</option></select></div>
        <div><label>&nbsp;</label><label class="chk"><input type="checkbox" name="yt_auto"> Upload every video automatically</label></div>
      </div>
      <button class="mini" type="button" id="yt_login" style="margin-top:10px">Connect YouTube account</button>
      <p class="hint">Without auto-upload, each finished video gets its own "Upload to YouTube" button. Unverified Google projects are forced to private by YouTube.</p>
    </details>
    <button class="mini" type="button" id="reset" style="margin-top:14px">Reset settings to defaults</button>
    <button class="go" id="go" type="submit">Generate video</button>
    <button class="stop" id="stop" type="button">Stop after the current video</button>
    <p class="status" id="status"></p>
  </form>

  <div class="card out" id="out">
    <p class="status">Your videos, titles, descriptions and stories will appear here.</p>
  </div>
</div></div>
<script>
const $=s=>document.querySelector(s), file=$('#file'), drop=$('#drop');
drop.onclick=()=>file.click();
drop.ondragover=e=>{e.preventDefault()};
drop.ondrop=e=>{e.preventDefault();file.files=e.dataTransfer.files;show()};
file.onchange=show;
function show(){const n=file.files.length;drop.textContent=n===0?'Click or drop video(s) here':
  (n===1?file.files[0].name+' ('+(file.files[0].size/1048576).toFixed(1)+' MB)':n+' clips selected');drop.classList.toggle('has',n>0)}
const F=$('#form'), KEY='storyVideoMaker.settings';
const SAVE=['topic','voice','speed','length','font_size','y_position','color','stroke_color','stroke_width',
  'highlight_color','highlight_every','max_gap','uppercase','whisper_model','pitch_hz','title_color','title_card','count','topic_mode','yt_privacy','yt_auto'];
function preview(){
  const g=n=>F.elements[n], w=135, k=w/1080, s=$('#sample');
  s.style.fontSize=(g('font_size').value*k)+'px'; s.style.color=g('color').value;
  s.style.webkitTextStroke=(g('stroke_width').value*2*k)+'px '+g('stroke_color').value;
  s.style.top=(g('y_position').value*100)+'%';
  s.textContent=g('uppercase').checked?'SAMPLE':'Sample';
}
function saveSettings(){try{const o={};SAVE.forEach(n=>{const e=F.elements[n];o[n]=e.type==='checkbox'?e.checked:e.value});
  localStorage.setItem(KEY,JSON.stringify(o))}catch(e){}}
function loadSettings(){try{const o=JSON.parse(localStorage.getItem(KEY)||'{}');
  SAVE.forEach(n=>{if(!(n in o))return;const e=F.elements[n];if(e.type==='checkbox')e.checked=o[n];else e.value=o[n]})}catch(e){}}
function updateMode(){
  const m=$('#mode').value;
  $('#m_single').classList.toggle('hide',m!=='single');
  $('#m_list').classList.toggle('hide',m!=='list');
  $('#m_ai').classList.toggle('hide',m!=='ai');
  updateBtn();
}
function updateBtn(){const n=Math.max(1,Math.min(50,parseInt($('#count').value)||1));
  $('#go').textContent=n===1?'Generate video':'Generate '+n+' videos'}
function topicLines(){return $('#topics').value.split(/\r?\n/).filter(l=>l.trim()&&!l.trim().startsWith('#')).length}
$('#topics').addEventListener('input',()=>{const n=topicLines();if(n>0){$('#count').value=Math.min(50,n);updateBtn()}});
$('#count').addEventListener('input',updateBtn);
$('#mode').addEventListener('change',updateMode);
$('#loadtxt').onclick=()=>$('#txtfile').click();
$('#txtfile').onchange=async e=>{const f=e.target.files[0];if(!f)return;$('#topics').value=await f.text();
  $('#topics').dispatchEvent(new Event('input'))};
loadSettings();preview();updateMode();
$('#reset').onclick=()=>{try{localStorage.removeItem(KEY)}catch(e){};location.reload()};
F.addEventListener('input',()=>{preview();saveSettings()});

const esc=t=>(t||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function block(label,text,id){return `<h3>${label}<button class="mini" onclick="copyText('${id}',this)" type="button">Copy</button></h3><div class="box" id="${id}">${esc(text)}</div>`}
function copyText(id,btn){navigator.clipboard.writeText(document.getElementById(id).innerText);btn.textContent='Copied';setTimeout(()=>btn.textContent='Copy',1200)}
function card(jobId,it){
  if(it.state==='error')return `<div class="vid"><h2>#${it.i} <small>${esc(it.topic)}</small></h2><p class="err">Failed: ${esc(it.error)}</p></div>`;
  return `<div class="vid"><h2>#${it.i} <small>${esc(it.topic)}</small></h2>
    <video controls preload="metadata" src="/video/${jobId}/${it.i}"></video>
    <a class="dl" href="/video/${jobId}/${it.i}?dl=1">Download video #${it.i}</a>`
    +'<div class="yt" id="yt'+it.i+'"></div>'+block('Title',it.title,'t'+it.i)+block('Description',it.description,'d'+it.i)+block('Story',it.story,'s'+it.i)+`</div>`;
}

let jobId=null, timer=null, shown=0;
const YTOPTS=[['private','Private'],['unlisted','Unlisted'],['public','Public']];
function ytRender(it){
  const el=document.getElementById('yt'+it.i); if(!el)return;
  const y=it.yt||{}, sig=JSON.stringify([y.state,y.progress,y.error,y.id]);
  if(el.dataset.sig===sig)return; el.dataset.sig=sig;
  if(y.state==='uploading')
    el.innerHTML=`<p class="status"><span class="spin"></span>Uploading to YouTube… ${y.progress||0}%</p>`;
  else if(y.state==='done')
    el.innerHTML=`<p class="ok">Uploaded to YouTube (${esc(y.privacy)}): <a href="${esc(y.url)}" target="_blank" rel="noopener">${esc(y.url)}</a></p>`;
  else{
    const cur=$('#yt_privacy').value;
    el.innerHTML=(y.state==='error'?`<p class="err">YouTube: ${esc(y.error)}</p>`:'')
      +`<div class="row"><select id="ytp${it.i}">`+YTOPTS.map(o=>`<option value="${o[0]}"${o[0]===cur?' selected':''}>${o[1]}</option>`).join('')
      +`</select><button class="mini ytbtn" type="button" onclick="ytUpload(${it.i})">Upload to YouTube</button></div>`;
  }
}
async function ytUpload(i){
  const r=await fetch('/youtube/upload/'+jobId+'/'+i,{method:'POST',body:new URLSearchParams({privacy:document.getElementById('ytp'+i).value})});
  if(!r.ok){const j=await r.json().catch(()=>({}));alert(j.error||'Upload failed');return}
  startPoll();poll();
}
async function ytStatus(){
  let s;try{s=await (await fetch('/youtube/status')).json()}catch(_){return}
  const el=$('#yt_state');
  el.textContent=!s.has_secrets?'client_secrets.json not found next to the script. Create an OAuth "Desktop app" client in Google Cloud Console (YouTube Data API v3) and save the JSON with that name.'
    :s.login==='running'?'Waiting for you to finish signing in in the browser window…'
    :s.login==='error'?'Sign-in failed: '+s.error
    :s.logged_in?'Connected to YouTube.':'Not connected yet. Click "Connect YouTube account" (it also asks on the first upload).';
  if(s.login==='running')setTimeout(ytStatus,2000);
}
$('#yt_login').onclick=async()=>{await fetch('/youtube/login',{method:'POST'});ytStatus()};
ytStatus();

function startPoll(){if(!timer)timer=setInterval(poll,2000)}
async function poll(){
  let s;try{s=await (await fetch('/status/'+jobId)).json()}catch(_){return}
  const done=s.items.filter(x=>x.state==='done'||x.state==='error').length;
  $('#barfill').style.width=(s.total?100*done/s.total:0)+'%';
  if(s.folder)$('#head').innerHTML=`<p class="saved">Saving each video + .txt to:<br>${esc(s.folder)}
    <br><button class="mini" type="button" onclick="fetch('/open-folder/${jobId}',{method:'POST'})">Open folder</button></p>`;
  while(shown<s.items.length&&['done','error','skipped'].includes(s.items[shown].state)){
    if(s.items[shown].state!=='skipped')$('#cards').insertAdjacentHTML('beforeend',card(jobId,s.items[shown]));shown++}
  s.items.forEach(it=>{if(it.state==='done')ytRender(it)});
  if(s.status==='running'){$('#status').innerHTML='<span class="spin"></span>'+esc(s.message)+(s.total>1?` (${done}/${s.total} finished)`:'');return}
  $('#go').disabled=false;$('#stop').style.display='none';
  $('#status').innerHTML=s.status==='error'?'<span class="err">Error: '+esc(s.error||'unknown')+'</span>':esc(s.message)+' — '+done+' video(s) saved.';
  if(!s.items.some(x=>x.yt&&x.yt.state==='uploading')){clearInterval(timer);timer=null}   // keep polling while YouTube uploads run
}
$('#stop').onclick=()=>{if(jobId){fetch('/cancel/'+jobId,{method:'POST'});$('#stop').textContent='Stopping after this video…'}};
F.onsubmit=async e=>{
  e.preventDefault();
  if(!file.files.length){$('#status').innerHTML='<span class="err">Choose a video first.</span>';return}
  $('#go').disabled=true;$('#stop').style.display='block';$('#stop').textContent='Stop after the current video';
  $('#status').innerHTML='<span class="spin"></span>Uploading…';
  const r=await fetch('/generate',{method:'POST',body:new FormData(F)});
  const j=await r.json();
  if(!r.ok){$('#status').innerHTML='<span class="err">'+esc(j.error)+'</span>';$('#go').disabled=false;$('#stop').style.display='none';return}
  if(timer){clearInterval(timer);timer=null}
  jobId=j.id; shown=0;
  $('#out').innerHTML='<div id="head"></div><div class="bar"><i id="barfill"></i></div><div id="cards"></div>';
  startPoll();
};
</script></body></html>"""


if __name__ == "__main__":
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
