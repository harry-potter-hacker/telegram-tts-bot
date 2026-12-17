import io
import os
import queue
import re
import threading
import time
import uuid
from typing import Dict, List, Optional, Set
from fastapi import FastAPI
import requests
from tts_engine import generate_stitched_audio, get_api_keys, mask_key, set_runtime_api_keys

app = FastAPI(title="Telegram TTS Queue Bot")

VOICES = {
    "tiger": {
        "label": "Tiger",
        "id": os.getenv("TIGER_VOICE_ID", "1810198292874f7692000ddd3c27b9c5").strip(),
    },
    "super_yoddha": {
        "label": "Super Yoddha",
        "id": os.getenv("SUPER_YODDHA_VOICE_ID", "cc206a530ca14a33a185af9e44332853").strip(),
    },
    "tiger_2": {
        "label": "Tiger 2",
        "id": os.getenv("TIGER_2_VOICE_ID", "66103274ee4f4a03820dd86b1d536be1").strip(),
    },
    "pankaj_jeena": {
        "label": "Pankaj Jeena",
        "id": os.getenv("PANKAJ_JEENA_VOICE_ID", "c84ee5f12da745588e25f37db58c4d14").strip(),
    },
    "arpit": {
        "label": "Arpit",
        "id": os.getenv("ARPIT_VOICE_ID", "66103274ee4f4a03820dd86b1d536be1").strip(),
    },
    "doctor": {
        "label": "Doctor",
        "id": os.getenv("DOCTOR_VOICE_ID", "c4fef8edbe7d4e068aeb7b7fbdd3cdf0").strip(),
    },
}

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "").strip()

MAX_BATCH_FILES = 20
MIN_WORKERS = 1
MAX_WORKERS = 40
DEFAULT_WORKERS = int(os.getenv("DEFAULT_MAX_WORKERS", "20"))

CURRENT_MAX_WORKERS = max(MIN_WORKERS, min(MAX_WORKERS, DEFAULT_WORKERS))
WORKERS_LOCK = threading.Lock()

TASK_QUEUE: queue.Queue = queue.Queue()
EPISODE_COUNTER = 0
COUNTER_LOCK = threading.Lock()

USER_VOICE_PREFS: Dict[str, str] = {}
PREFS_LOCK = threading.Lock()

PENDING_UPLOADS: Dict[str, dict] = {}
PENDING_LOCK = threading.Lock()
PENDING_TTL_SECONDS = 1800

_RUNTIME_ALLOWED_USERS: Set[str] = set()
_ALLOWED_USERS_LOCK = threading.Lock()

STARTED_LOCK = threading.Lock()
QUEUE_WORKER_STARTED = False
BOT_POLLER_STARTED = False


def _get_owner_id() -> str:
    return (os.getenv("OWNER_ID") or "").strip()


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


def _fetch_supabase_users() -> Optional[Set[str]]:
    url, key = _supabase_config()
    if not url or not key:
        return None
    try:
        resp = requests.get(
            f"{url}/rest/v1/allowed_users",
            params={"select": "user_id"},
            headers=_supabase_headers(key),
            timeout=15,
        )
        if resp.status_code == 200:
            rows = resp.json()
            return {
                str(row.get("user_id", "")).strip()
                for row in rows
                if str(row.get("user_id", "")).strip()
            }
    except Exception:
        pass
    return None


def _upsert_supabase_users(user_ids: List[str], added_by: str) -> bool:
    url, key = _supabase_config()
    if not url or not key or not user_ids:
        return False
    payload = [{"user_id": uid, "added_by": added_by} for uid in user_ids]
    try:
        resp = requests.post(
            f"{url}/rest/v1/allowed_users",
            params={"on_conflict": "user_id"},
            headers=_supabase_headers(key),
            json=payload,
            timeout=15,
        )
        return resp.status_code in (200, 201, 204)
    except Exception:
        return False


def _delete_supabase_user(user_id: str) -> bool:
    url, key = _supabase_config()
    if not url or not key or not user_id:
        return False
    try:
        resp = requests.delete(
            f"{url}/rest/v1/allowed_users",
            params={"user_id": f"eq.{user_id}"},
            headers=_supabase_headers(key),
            timeout=15,
        )
        return resp.status_code in (200, 204)
    except Exception:
        return False


def _env_allowed_user_ids() -> Set[str]:
    allowed: Set[str] = set()
    for env_name in ("ALLOWED_USER_IDS", "OWNER_ID"):
        raw = os.getenv(env_name, "")
        for part in re.split(r"[,\n;]+", raw):
            uid = part.strip()
            if uid:
                allowed.add(uid)
    return allowed


def _parse_user_ids(raw_text: str) -> List[str]:
    ids: List[str] = []
    for part in re.split(r"[,\s;]+", (raw_text or "").strip()):
        uid = part.strip()
        if uid and uid.isdigit() and uid not in ids:
            ids.append(uid)
    return ids


def _get_allowed_user_ids() -> Set[str]:
    owner_id = _get_owner_id()
    users: Set[str] = _env_allowed_user_ids()

    sb_users = _fetch_supabase_users()
    with _ALLOWED_USERS_LOCK:
        if sb_users is not None:
            _RUNTIME_ALLOWED_USERS.clear()
            _RUNTIME_ALLOWED_USERS.update(sb_users)
        users.update(_RUNTIME_ALLOWED_USERS)

    if owner_id:
        users.add(owner_id)
    return users


def _allow_users_runtime(user_ids: List[str], added_by: str = "") -> Set[str]:
    _upsert_supabase_users(user_ids, added_by=added_by)
    with _ALLOWED_USERS_LOCK:
        for uid in user_ids:
            _RUNTIME_ALLOWED_USERS.add(uid)
    return _get_allowed_user_ids()


def _remove_user_runtime(user_id: str) -> tuple[bool, Set[str]]:
    owner_id = _get_owner_id()
    clean_uid = (user_id or "").strip()
    if not clean_uid or (owner_id and clean_uid == owner_id):
        return False, _get_allowed_user_ids()

    _delete_supabase_user(clean_uid)
    with _ALLOWED_USERS_LOCK:
        was_in_runtime = clean_uid in _RUNTIME_ALLOWED_USERS
        _RUNTIME_ALLOWED_USERS.discard(clean_uid)

    still_in_env = clean_uid in _env_allowed_user_ids()
    removed = (was_in_runtime or True) and not still_in_env
    return removed, _get_allowed_user_ids()


def _is_user_allowed(uid: Optional[str]) -> bool:
    allowed = _get_allowed_user_ids()
    clean_uid = (uid or "").strip()
    return bool(allowed and clean_uid and clean_uid in allowed)


def _is_owner(uid: Optional[str]) -> bool:
    owner_id = _get_owner_id()
    clean_uid = (uid or "").strip()
    return bool(owner_id and clean_uid and clean_uid == owner_id)


def _get_current_workers() -> int:
    with WORKERS_LOCK:
        return CURRENT_MAX_WORKERS


def _set_current_workers(val: int) -> int:
    clamped = max(MIN_WORKERS, min(MAX_WORKERS, int(val)))
    with WORKERS_LOCK:
        global CURRENT_MAX_WORKERS
        CURRENT_MAX_WORKERS = clamped
    return clamped


def _get_user_voice(uid: str) -> str:
    with PREFS_LOCK:
        voice_key = USER_VOICE_PREFS.get(uid, "tiger")
    return voice_key if voice_key in VOICES else "tiger"


def _set_user_voice(uid: str, voice_key: str) -> str:
    clean = (voice_key or "").strip().lower()
    if clean not in VOICES:
        raise ValueError("Choose 'tiger', 'super_yoddha', 'tiger_2', 'pankaj_jeena', 'arpit', or 'doctor'.")
    with PREFS_LOCK:
        USER_VOICE_PREFS[uid] = clean
    return clean


def _cleanup_pending_uploads():
    now = time.time()
    with PENDING_LOCK:
        expired = [
            token for token, item in PENDING_UPLOADS.items()
            if now - item.get("created_at", now) > PENDING_TTL_SECONDS
        ]
        for token in expired:
            del PENDING_UPLOADS[token]


def _next_episode_number() -> int:
    with COUNTER_LOCK:
        global EPISODE_COUNTER
        EPISODE_COUNTER += 1
        return EPISODE_COUNTER


def _send_telegram_message(chat_id: str, text: str):
    if not BOT_TOKEN or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={"chat_id": chat_id, "text": text[:4000]},
            timeout=20,
        )
    except Exception:
        pass


def _broadcast_to_allowed_users(text: str) -> tuple[int, int]:
    users = sorted(_get_allowed_user_ids())
    sent = 0
    failed = 0
    for target_uid in users:
        if not BOT_TOKEN or not target_uid:
            failed += 1
            continue
        try:
            resp = requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                json={"chat_id": target_uid, "text": text[:4000]},
                timeout=15,
            )
            if resp.status_code == 200 and resp.json().get("ok"):
                sent += 1
            else:
                failed += 1
        except Exception:
            failed += 1
        time.sleep(0.05)  # small delay to avoid Telegram rate limits
    return sent, failed


def _send_voice_choice_prompt(chat_id: str, token: str, filename: str, char_count: int):
    if not BOT_TOKEN or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": (
                    f"File: {filename} ({char_count} chars)\n"
                    "Is episode ke liye kaun si voice chahiye?"
                ),
                "reply_markup": {
                    "inline_keyboard": [
                        [
                            {"text": "Tiger", "callback_data": f"pickvoice|{token}|tiger"},
                            {"text": "Super Yoddha", "callback_data": f"pickvoice|{token}|super_yoddha"},
                        ],
                        [
                            {"text": "Tiger 2", "callback_data": f"pickvoice|{token}|tiger_2"},
                            {"text": "Pankaj Jeena", "callback_data": f"pickvoice|{token}|pankaj_jeena"},
                        ],
                        [
                            {"text": "Arpit", "callback_data": f"pickvoice|{token}|arpit"},
                            {"text": "Doctor", "callback_data": f"pickvoice|{token}|doctor"},
                        ],
                        [
                            {"text": "Queue All Pending (Current Voice)", "callback_data": f"queueall|{token}"},
                        ],
                    ]
                },
            },
            timeout=20,
        )
    except Exception:
        pass


def _answer_callback(callback_query_id: str, text: str):
    if not BOT_TOKEN or not callback_query_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/answerCallbackQuery",
            json={"callback_query_id": callback_query_id, "text": text[:200]},
            timeout=15,
        )
    except Exception:
        pass


def _edit_message_text(chat_id: str, message_id: int, text: str):
    if not BOT_TOKEN or not chat_id or not message_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/editMessageText",
            json={
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text[:4000],
            },
            timeout=20,
        )
    except Exception:
        pass


def _send_audio_to_target(
    target_chat_id: str,
    audio_bytes: bytes,
    filename: str,
    title: str,
    caption: str,
) -> tuple[bool, Optional[str]]:
    if not BOT_TOKEN or not target_chat_id:
        return False, "BOT_TOKEN or target chat_id missing."

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendAudio"
    try:
        resp = requests.post(
            url,
            data={
                "chat_id": target_chat_id,
                "title": title[:64],
                "caption": caption[:1024],
            },
            files={
                "audio": (filename, audio_bytes, "audio/mpeg"),
            },
            timeout=180,
        )
        if resp.status_code == 200 and resp.json().get("ok"):
            return True, None
        return False, f"sendAudio failed ({resp.status_code}): {resp.text[:200]}"
    except Exception as exc:
        return False, f"Upload error: {exc}"


def _send_txt_to_target(
    target_chat_id: str,
    script_text: str,
    source_filename: str,
    caption: str,
) -> tuple[bool, Optional[str]]:
    if not BOT_TOKEN or not target_chat_id:
        return False, "BOT_TOKEN or target chat_id missing."

    clean_name = os.path.basename((source_filename or "script.txt").strip())
    if not clean_name.lower().endswith(".txt"):
        base = os.path.splitext(clean_name)[0] or "script"
        clean_name = f"{base}.txt"

    txt_stream = io.BytesIO(script_text.encode("utf-8"))
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument"
    try:
        resp = requests.post(
            url,
            data={
                "chat_id": target_chat_id,
                "caption": caption[:1024],
            },
            files={
                "document": (clean_name, txt_stream, "text/plain"),
            },
            timeout=60,
        )
        if resp.status_code == 200 and resp.json().get("ok"):
            return True, None
        return False, f"sendDocument failed ({resp.status_code}): {resp.text[:200]}"
    except Exception as exc:
        return False, f"TXT upload error: {exc}"


def _enqueue_episode(
    owner_uid: str,
    text: str,
    filename: str,
    voice_key: str,
    notify_chat_id: str,
) -> dict:
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Script text is empty.")

    voice_cfg = VOICES.get(voice_key)
    if not voice_cfg or not voice_cfg["id"]:
        raise ValueError("Invalid voice selected.")

    order_num = _next_episode_number()
    raw_name = os.path.basename((filename or f"episode_{order_num}.txt").strip())
    base_name = os.path.splitext(raw_name)[0] or f"episode_{order_num}"
    output_filename = f"{base_name}_{voice_key}.mp3"

    task = {
        "order": order_num,
        "owner_uid": owner_uid,
        "source_filename": raw_name,
        "filename": output_filename,
        "voice": voice_cfg["label"],
        "voice_id": voice_cfg["id"],
        "characters": len(cleaned_text),
        "text": cleaned_text,
        "notify_chat_id": notify_chat_id,
    }
    TASK_QUEUE.put(task)
    return {
        "order": order_num,
        "source_filename": raw_name,
        "filename": output_filename,
        "characters": len(cleaned_text),
        "queue_size": TASK_QUEUE.qsize(),
    }


def _sequential_episode_worker():
    """Processes queued episodes one by one while using concurrent chunk workers."""
    while True:
        task = TASK_QUEUE.get()
        order_num = task["order"]
        source_name = task["source_filename"]
        out_name = task["filename"]
        voice_label = task["voice"]
        voice_id = task["voice_id"]
        script_text = task["text"]
        notify_chat_id = task.get("notify_chat_id")

        try:
            workers_now = _get_current_workers()
            audio_io = generate_stitched_audio(
                script_text=script_text,
                voice_id=voice_id,
                max_workers=workers_now,
            )
            audio_bytes = audio_io.getvalue()

            base_title = os.path.splitext(out_name)[0]
            caption = (
                f"Episode #{order_num}: {source_name}\n"
                f"Voice: {voice_label}\n"
                f"File: {out_name}"
            )
            txt_caption = (
                f"Script #{order_num}: {source_name}\n"
                f"Voice: {voice_label}"
            )

            # Bot chat mein seedha audio bhejein
            bot_chat_ok = False
            bot_chat_err = None
            if notify_chat_id:
                bot_chat_ok, bot_chat_err = _send_audio_to_target(
                    target_chat_id=notify_chat_id,
                    audio_bytes=audio_bytes,
                    filename=out_name,
                    title=base_title,
                    caption=caption,
                )

            # Agar CHANNEL_ID set hai toh wahan audio aur .txt dono bhej dein
            channel_note = ""
            if CHANNEL_ID:
                ch_ok, ch_err = _send_audio_to_target(
                    target_chat_id=CHANNEL_ID,
                    audio_bytes=audio_bytes,
                    filename=out_name,
                    title=base_title,
                    caption=caption,
                )
                txt_ok, txt_err = _send_txt_to_target(
                    target_chat_id=CHANNEL_ID,
                    script_text=script_text,
                    source_filename=source_name,
                    caption=txt_caption,
                )
                parts_note = [
                    "Channel audio: ok" if ch_ok else f"Channel audio err: {ch_err}",
                    "Channel .txt: ok" if txt_ok else f"Channel .txt err: {txt_err}",
                ]
                channel_note = " | " + " | ".join(parts_note)

            if notify_chat_id and not bot_chat_ok:
                _send_telegram_message(
                    notify_chat_id,
                    f"Completed #{order_num} ({out_name}), par audio send error: {bot_chat_err}{channel_note}",
                )
            elif notify_chat_id and channel_note:
                _send_telegram_message(
                    notify_chat_id,
                    f"Completed #{order_num} ({out_name}){channel_note}",
                )

        except Exception as exc:
            if notify_chat_id:
                _send_telegram_message(
                    notify_chat_id,
                    f"Failed #{order_num} ({source_name}): {exc}",
                )
        finally:
            TASK_QUEUE.task_done()


def _handle_telegram_update(update: dict):
    _cleanup_pending_uploads()

    callback = update.get("callback_query")
    if callback:
        cb_id = str(callback.get("id", ""))
        from_user = callback.get("from", {})
        uid = str(from_user.get("id", ""))
        cb_msg = callback.get("message") or {}
        chat_id = str(cb_msg.get("chat", {}).get("id", ""))
        message_id = cb_msg.get("message_id")
        data = (callback.get("data") or "").strip()

        if not _is_user_allowed(uid):
            _answer_callback(cb_id, "Unauthorized user.")
            return

        parts = data.split("|")
        if len(parts) == 3 and parts[0] == "pickvoice":
            _, token, chosen_voice = parts
            with PENDING_LOCK:
                pending = PENDING_UPLOADS.pop(token, None)

            if not pending:
                _answer_callback(cb_id, "Prompt expire ya pehle hi queue ho chuka hai.")
                return

            if pending.get("owner_uid") != uid:
                with PENDING_LOCK:
                    PENDING_UPLOADS[token] = pending
                _answer_callback(cb_id, "Sirf jisne file bheji hai wahi voice choose kar sakta hai.")
                return

            try:
                _set_user_voice(uid, chosen_voice)
                job = _enqueue_episode(
                    owner_uid=uid,
                    text=pending["text"],
                    filename=pending["filename"],
                    voice_key=chosen_voice,
                    notify_chat_id=chat_id,
                )
                _answer_callback(cb_id, f"Queued with {VOICES[chosen_voice]['label']}")
                _edit_message_text(
                    chat_id,
                    message_id,
                    f"Queued #{job['order']}: {job['source_filename']}\n"
                    f"Voice: {VOICES[chosen_voice]['label']} | Chars: {job['characters']} | "
                    f"Ahead in queue: {max(0, job['queue_size'] - 1)}",
                )
            except Exception as exc:
                _answer_callback(cb_id, "Queue error")
                _edit_message_text(chat_id, message_id, f"Queue error: {exc}")
            return

        if len(parts) == 2 and parts[0] == "queueall":
            _, token = parts
            chosen_voice = _get_user_voice(uid)
            queued_jobs = []
            skipped_full = 0

            with PENDING_LOCK:
                if token not in PENDING_UPLOADS:
                    _answer_callback(cb_id, "Prompt expire ya pehle hi queue ho chuka hai.")
                    return
                if PENDING_UPLOADS[token].get("owner_uid") != uid:
                    _answer_callback(cb_id, "Sirf file bhejne wala user queue kar sakta hai.")
                    return

                user_tokens = [
                    k for k, v in PENDING_UPLOADS.items()
                    if v.get("owner_uid") == uid
                ]
                for t in user_tokens:
                    if TASK_QUEUE.qsize() >= MAX_BATCH_FILES:
                        skipped_full += 1
                        continue
                    item = PENDING_UPLOADS.pop(t)
                    try:
                        job = _enqueue_episode(
                            owner_uid=uid,
                            text=item["text"],
                            filename=item["filename"],
                            voice_key=chosen_voice,
                            notify_chat_id=chat_id,
                        )
                        queued_jobs.append(job)
                    except Exception:
                        pass

            if not queued_jobs:
                _answer_callback(cb_id, "Koi pending file queue nahi ho saki.")
                return

            _answer_callback(cb_id, f"{len(queued_jobs)} files queued ({VOICES[chosen_voice]['label']})")
            summary_lines = [f"- #{j['order']}: {j['source_filename']}" for j in queued_jobs[:10]]
            if len(queued_jobs) > 10:
                summary_lines.append(f"...aur {len(queued_jobs) - 10} files")
            extra_note = f"\nBatch limit ki wajah se {skipped_full} bachi rahein." if skipped_full else ""
            _edit_message_text(
                chat_id,
                message_id,
                f"Queued {len(queued_jobs)} file(s) with {VOICES[chosen_voice]['label']}:\n"
                + "\n".join(summary_lines)
                + extra_note,
            )
        return

    msg = update.get("message") or update.get("edited_message")
    if not msg:
        return

    chat_id = str(msg.get("chat", {}).get("id", ""))
    from_user = msg.get("from", {})
    uid = str(from_user.get("id", ""))

    if not _is_user_allowed(uid):
        _send_telegram_message(chat_id, "Unauthorized: Your User ID is not allowed.")
        return

    text = (msg.get("text") or "").strip()
    doc = msg.get("document")

    if text.startswith("/start") or text.startswith("/status"):
        voice_now = _get_user_voice(uid)
        _send_telegram_message(
            chat_id,
            f"Bot Ready!\n"
            f"Default Voice: {voice_now} | Workers: {_get_current_workers()} | Keys: {len(get_api_keys())} | Pending Queue: {TASK_QUEUE.qsize()}\n\n"
            "Send .txt files (up to ~20 at a time)—har file par voice (Tiger / Super Yoddha / Tiger 2 / Pankaj Jeena / Arpit / Doctor) choose karne ka option aayega aur MP3 yahin chat mein milega.\n"
            "User Commands:\n"
            "/voice tiger | super_yoddha | tiger_2 | pankaj_jeena | arpit | doctor\n"
            "/status\n\n"
            "Owner Commands:\n"
            "/allowuser <id1,id2,...>\n"
            "/removeuser <id>\n"
            "/users\n"
            "/workers <1-40>\n"
            "/addkeys <k1,k2,...>\n"
            "/replacekeys <k1,k2,...>\n"
            "/keys\n"
            "/broadcast <message>",
        )
        return

    if text.startswith("/voice"):
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            _send_telegram_message(chat_id, f"Current voice: {_get_user_voice(uid)}")
            return
        try:
            chosen = _set_user_voice(uid, parts[1])
            _send_telegram_message(chat_id, f"Voice set to: {chosen}")
        except ValueError as exc:
            _send_telegram_message(chat_id, str(exc))
        return

    if text.startswith("/allowuser"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can allow users.")
            return
        _, _, raw_ids = text.partition(" ")
        new_ids = _parse_user_ids(raw_ids)
        if not new_ids:
            _send_telegram_message(chat_id, "Usage: /allowuser 123456789, 987654321")
            return
        updated_users = _allow_users_runtime(new_ids, added_by=uid)
        _send_telegram_message(
            chat_id,
            f"Allowed {len(new_ids)} user ID(s).\nTotal allowed users: {len(updated_users)}",
        )
        return

    if text.startswith("/removeuser"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can remove users.")
            return
        parts = text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            _send_telegram_message(chat_id, "Usage: /removeuser 123456789")
            return
        target_uid = parts[1].strip()
        removed, updated_users = _remove_user_runtime(target_uid)
        if not removed:
            _send_telegram_message(
                chat_id,
                "User not removed (either Owner ID or not in allowed list).",
            )
            return
        _send_telegram_message(
            chat_id,
            f"Removed user {target_uid}.\nTotal allowed users: {len(updated_users)}",
        )
        return

    if text.startswith("/users"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can view allowed users.")
            return
        users_list = sorted(_get_allowed_user_ids())
        formatted = "\n".join(f"- {u}" for u in users_list) if users_list else "None"
        _send_telegram_message(chat_id, f"Allowed Users ({len(users_list)}):\n{formatted}")
        return

    if text.startswith("/workers"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can change workers.")
            return
        parts = text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip().isdigit():
            _send_telegram_message(chat_id, f"Current workers: {_get_current_workers()}")
            return
        updated = _set_current_workers(int(parts[1].strip()))
        _send_telegram_message(chat_id, f"max_workers updated to {updated}.")
        return

    if text.startswith("/addkeys") or text.startswith("/replacekeys"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can manage API keys.")
            return
        cmd, _, raw_keys = text.partition(" ")
        if not raw_keys.strip():
            _send_telegram_message(chat_id, "Provide one or more API keys after command.")
            return
        mode = "replace" if cmd.startswith("/replacekeys") else "add"
        keys_now = set_runtime_api_keys(raw_keys, mode=mode, added_by=uid)
        _send_telegram_message(chat_id, f"Keys {mode}d. Active keys: {len(keys_now)}")
        return

    if text.startswith("/keys"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can view keys.")
            return
        keys_now = get_api_keys()
        masked_list = ", ".join(mask_key(k) for k in keys_now[:15])
        _send_telegram_message(chat_id, f"Total active keys: {len(keys_now)}\n{masked_list}")
        return

    if text.startswith("/broadcast"):
        if not _is_owner(uid):
            _send_telegram_message(chat_id, "Only Owner ID can broadcast.")
            return
        _, _, broadcast_msg = text.partition(" ")
        broadcast_msg = broadcast_msg.strip()
        if not broadcast_msg:
            _send_telegram_message(chat_id, "Usage: /broadcast Your message here")
            return
        sent, failed = _broadcast_to_allowed_users(broadcast_msg)
        _send_telegram_message(
            chat_id,
            f"Broadcast complete!\nSent: {sent} | Failed: {failed}",
        )
        return

    if doc:
        if TASK_QUEUE.qsize() >= MAX_BATCH_FILES:
            _send_telegram_message(
                chat_id,
                f"Queue currently has {TASK_QUEUE.qsize()} items (max batch limit {MAX_BATCH_FILES}). Thoda wait karein.",
            )
            return

        file_name = doc.get("file_name") or "episode.txt"
        if not file_name.lower().endswith(".txt"):
            _send_telegram_message(chat_id, "Please send a .txt file.")
            return

        try:
            file_id = doc["file_id"]
            info_resp = requests.get(
                f"https://api.telegram.org/bot{BOT_TOKEN}/getFile",
                params={"file_id": file_id},
                timeout=20,
            ).json()
            if not info_resp.get("ok"):
                raise RuntimeError("Failed to get file info from Telegram.")

            file_path = info_resp["result"]["file_path"]
            content_resp = requests.get(
                f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}",
                timeout=30,
            )
            script_text = content_resp.content.decode("utf-8", errors="replace").strip()
            if not script_text:
                _send_telegram_message(chat_id, f"{file_name} is empty.")
                return

            token = uuid.uuid4().hex[:12]
            with PENDING_LOCK:
                PENDING_UPLOADS[token] = {
                    "owner_uid": uid,
                    "filename": file_name,
                    "text": script_text,
                    "created_at": time.time(),
                }
            _send_voice_choice_prompt(chat_id, token, file_name, len(script_text))
        except Exception as exc:
            _send_telegram_message(chat_id, f"Queue error for {file_name}: {exc}")


def _clear_webhook_if_any():
    if not BOT_TOKEN:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/deleteWebhook",
            params={"drop_pending_updates": False},
            timeout=15,
        )
    except Exception:
        pass


def _telegram_poller_loop():
    if not BOT_TOKEN:
        return
    _clear_webhook_if_any()
    offset = 0
    while True:
        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates",
                params={"offset": offset, "timeout": 25},
                timeout=35,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("ok"):
                    for upd in data.get("result", []):
                        offset = upd["update_id"] + 1
                        _handle_telegram_update(upd)
            else:
                time.sleep(3)
        except Exception:
            time.sleep(3)


def _ensure_background_services():
    global QUEUE_WORKER_STARTED, BOT_POLLER_STARTED
    with STARTED_LOCK:
        if not QUEUE_WORKER_STARTED:
            threading.Thread(target=_sequential_episode_worker, daemon=True).start()
            QUEUE_WORKER_STARTED = True
        if BOT_TOKEN and not BOT_POLLER_STARTED:
            threading.Thread(target=_telegram_poller_loop, daemon=True).start()
            BOT_POLLER_STARTED = True


@app.on_event("startup")
def on_startup():
    _ensure_background_services()


@app.get("/")
def health():
    _ensure_background_services()
    return {
        "status": "ok",
        "pending_queue": TASK_QUEUE.qsize(),
        "max_workers": _get_current_workers(),
        "active_keys": len(get_api_keys()),
    }
