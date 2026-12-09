import io
import os
import random
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, List, Optional
from dotenv import load_dotenv
from pydub import AudioSegment
import requests

load_dotenv()

FISH_TTS_URL = "https://api.fish.audio/v1/tts"
FISH_MODEL = "s3-pro-free"
DEFAULT_MAX_CHARS = 480
SILENCE_PAUSE_MS = 250
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}

_RUNTIME_KEYS: List[str] = []
_RUNTIME_KEYS_LOCK = threading.Lock()


def _supabase_config() -> tuple[str, str]:
    url = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        or os.getenv("SUPABASE_KEY")
        or os.getenv("SUPABASE_ANON_KEY")
        or ""
    ).strip()
    return url, key


def _supabase_headers(key: str) -> dict:
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates",
    }


def _fetch_supabase_keys() -> Optional[List[str]]:
    url, key = _supabase_config()
    if not url or not key:
        return None
    try:
        resp = requests.get(
            f"{url}/rest/v1/fish_api_keys",
            params={"select": "api_key", "order": "created_at.asc"},
            headers=_supabase_headers(key),
            timeout=15,
        )
        if resp.status_code == 200:
            rows = resp.json()
            keys: List[str] = []
            for row in rows:
                k = str(row.get("api_key", "")).strip()
                if k and k not in keys:
                    keys.append(k)
            return keys
    except Exception:
        pass
    return None


def _upsert_supabase_keys(api_keys: List[str], added_by: str = "") -> bool:
    url, key = _supabase_config()
    if not url or not key or not api_keys:
        return False
    payload = [{"api_key": k, "added_by": added_by} for k in api_keys]
    try:
        resp = requests.post(
            f"{url}/rest/v1/fish_api_keys",
            params={"on_conflict": "api_key"},
            headers=_supabase_headers(key),
            json=payload,
            timeout=15,
        )
        return resp.status_code in (200, 201, 204)
    except Exception:
        return False


def _replace_supabase_keys(api_keys: List[str], added_by: str = "") -> bool:
    url, key = _supabase_config()
    if not url or not key:
        return False
    try:
        requests.delete(
            f"{url}/rest/v1/fish_api_keys",
            params={"api_key": "neq."},
            headers=_supabase_headers(key),
            timeout=15,
        )
        if api_keys:
            return _upsert_supabase_keys(api_keys, added_by=added_by)
        return True
    except Exception:
        return False


def _parse_keys_raw(raw_items: Iterable[str]) -> List[str]:
    parsed: List[str] = []
    for item in raw_items:
        if not item:
            continue
        for part in re.split(r"[,\n;]+", str(item)):
            cleaned = part.strip()
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return parsed


def _env_api_keys() -> List[str]:
    keys: List[str] = []
    multi_key_env = os.getenv("FISH_API_KEYS", "")
    if multi_key_env:
        for k in _parse_keys_raw([multi_key_env]):
            if k not in keys:
                keys.append(k)

    single_key_env = (os.getenv("FISH_API_KEY") or "").strip()
    if single_key_env and single_key_env not in keys:
        keys.append(single_key_env)

    for env_name, env_val in sorted(os.environ.items()):
        if re.fullmatch(r"FISH_API_KEY_\d+", env_name):
            cleaned = (env_val or "").strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)

    return keys


def set_runtime_api_keys(keys_input, mode: str = "add", added_by: str = "") -> List[str]:
    """Add, replace, or clear Fish Audio API keys at runtime and sync to Supabase."""
    incoming = (
        _parse_keys_raw(keys_input)
        if isinstance(keys_input, (list, tuple, set))
        else _parse_keys_raw([keys_input or ""])
    )
    mode_clean = (mode or "add").strip().lower()

    with _RUNTIME_KEYS_LOCK:
        existing_sb = _fetch_supabase_keys()
        base = list(_RUNTIME_KEYS)
        if existing_sb:
            for k in existing_sb:
                if k not in base:
                    base.append(k)
        if not base:
            base = _env_api_keys()

        if mode_clean == "replace":
            updated = list(incoming)
            _replace_supabase_keys(updated, added_by=added_by)
        elif mode_clean == "clear":
            updated = []
            _replace_supabase_keys([], added_by=added_by)
        else:
            updated = list(base)
            for k in incoming:
                if k not in updated:
                    updated.append(k)
            _upsert_supabase_keys(incoming, added_by=added_by)

        _RUNTIME_KEYS.clear()
        _RUNTIME_KEYS.extend(updated)
        return list(_RUNTIME_KEYS)


def get_api_keys() -> List[str]:
    """Return merged keys from environment, Supabase, and runtime memory."""
    merged: List[str] = []

    for k in _env_api_keys():
        if k not in merged:
            merged.append(k)

    sb_keys = _fetch_supabase_keys()
    with _RUNTIME_KEYS_LOCK:
        if sb_keys is not None:
            _RUNTIME_KEYS.clear()
            _RUNTIME_KEYS.extend(sb_keys)

        for k in _RUNTIME_KEYS:
            if k not in merged:
                merged.append(k)

    return merged


def mask_key(key: str) -> str:
    k = (key or "").strip()
    if len(k) <= 8:
        return "***"
    return f"{k[:4]}...{k[-4:]}"


def _clean_error_detail(raw_text: str) -> str:
    no_html = re.sub(r"<[^>]+>", " ", raw_text or "")
    compact = re.sub(r"\s+", " ", no_html).strip()
    return compact[:220] if compact else "empty response body"


def split_text_into_chunks(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> List[str]:
    """Split text along sentence/purnaram boundaries within max_chars."""
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    if not normalized:
        return []

    sentences = re.split(r"(?<=[.!?।])\s+", normalized)
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""

            words = sentence.split(" ")
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        chunks.append(word_buf)
                    if len(word) > max_chars:
                        for i in range(0, len(word), max_chars):
                            chunks.append(word[i : i + max_chars])
                        word_buf = ""
                    else:
                        word_buf = word
            if word_buf:
                current = word_buf
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def _synthesize_chunk_with_retry(
    chunk_text: str,
    voice_id: str,
    api_keys: List[str],
    start_key_index: int = 0,
    max_rounds: int = 3,
    timeout_sec: int = 45,
) -> tuple[bytes, int]:
    """Rotate across available API keys with backoff retries on transient errors."""
    valid_keys = [k.strip() for k in api_keys if k and k.strip()]
    if not valid_keys:
        raise RuntimeError("No valid Fish Audio API keys found.")

    num_keys = len(valid_keys)
    key_cursor = start_key_index % num_keys
    last_error = "unknown error"

    for round_idx in range(max_rounds):
        for offset in range(num_keys):
            idx = (key_cursor + offset) % num_keys
            api_key = valid_keys[idx]

            try:
                resp = requests.post(
                    FISH_TTS_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "model": FISH_MODEL,
                    },
                    json={
                        "text": chunk_text,
                        "reference_id": voice_id,
                        "format": "mp3",
                        "mp3_bitrate": 128,
                        "latency": "balanced",
                    },
                    timeout=timeout_sec,
                )

                if resp.status_code == 200 and resp.content:
                    next_idx = (idx + 1) % num_keys
                    return resp.content, next_idx

                detail = _clean_error_detail(resp.text)
                last_error = (
                    f"[round {round_idx + 1}/{max_rounds}, key #{idx + 1}/{num_keys}] "
                    f"HTTP {resp.status_code}: {detail}"
                )

                if resp.status_code not in TRANSIENT_STATUS_CODES:
                    continue

            except requests.RequestException as exc:
                last_error = (
                    f"[round {round_idx + 1}/{max_rounds}, key #{idx + 1}/{num_keys}] "
                    f"Network error: {_clean_error_detail(str(exc))}"
                )

        key_cursor = (key_cursor + 1) % num_keys

        if round_idx < max_rounds - 1:
            sleep_time = min(20, (2 * (round_idx + 1))) + random.uniform(0.2, 1.0)
            time.sleep(sleep_time)

    raise RuntimeError(f"All API keys failed for chunk. Last error: {last_error}")


def stitch_mp3_chunks(mp3_chunks: List[bytes], pause_ms: int = SILENCE_PAUSE_MS) -> io.BytesIO:
    """Stitch MP3 chunks in exact order with silence pauses using pydub/ffmpeg."""
    if not mp3_chunks:
        raise RuntimeError("No audio chunks generated to stitch.")

    combined = AudioSegment.empty()
    silence = AudioSegment.silent(duration=pause_ms) if pause_ms > 0 else None

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, chunk_bytes in enumerate(mp3_chunks):
            part_path = os.path.join(tmp_dir, f"part_{idx:04d}.mp3")
            with open(part_path, "wb") as f:
                f.write(chunk_bytes)

            segment = AudioSegment.from_mp3(part_path)
            if idx == 0:
                combined = segment
            else:
                if silence is not None:
                    combined += silence
                combined += segment

    output_io = io.BytesIO()
    combined.export(output_io, format="mp3", bitrate="128k")
    output_io.seek(0)
    return output_io


def generate_stitched_audio(
    script_text: str,
    voice_id: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    pause_ms: int = SILENCE_PAUSE_MS,
    max_workers: int = 8,
) -> io.BytesIO:
    """Full pipeline: chunk text -> concurrent chunk synthesis -> stitch MP3."""
    if not voice_id or not voice_id.strip():
        raise ValueError("A valid voice_id is required.")

    api_keys = get_api_keys()
    if not api_keys:
        raise RuntimeError("No Fish Audio API keys configured.")

    chunks = split_text_into_chunks(script_text, max_chars=max_chars)
    if not chunks:
        raise ValueError("Script text is empty after cleaning.")

    num_keys = len(api_keys)
    workers = max(1, min(max_workers, len(chunks), num_keys))
    mp3_parts: List[bytes] = [b""] * len(chunks)

    if workers == 1:
        key_idx = 0
        for idx, chunk in enumerate(chunks):
            mp3_bytes, key_idx = _synthesize_chunk_with_retry(
                chunk_text=chunk,
                voice_id=voice_id.strip(),
                api_keys=api_keys,
                start_key_index=key_idx,
                max_rounds=3,
                timeout_sec=45,
            )
            mp3_parts[idx] = mp3_bytes
    else:
        def _run_chunk(item):
            idx, chunk_text = item
            start_idx = idx % num_keys
            audio_bytes, _ = _synthesize_chunk_with_retry(
                chunk_text=chunk_text,
                voice_id=voice_id.strip(),
                api_keys=api_keys,
                start_key_index=start_idx,
                max_rounds=3,
                timeout_sec=45,
            )
            return idx, audio_bytes

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_run_chunk, item) for item in enumerate(chunks)]
            for fut in as_completed(futures):
                idx, audio_bytes = fut.result()
                mp3_parts[idx] = audio_bytes

    return stitch_mp3_chunks(mp3_parts, pause_ms=pause_ms)
