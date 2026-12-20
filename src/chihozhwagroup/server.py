"""The support app's back end: customer chat, and the admin's audit of everything it did.

    uv run python -m chihozhwagroup.server serve
    uv run python -m chihozhwagroup.server create-admin --email someone@example.com

`serve` listens on 127.0.0.1:8770 and answers only requests addressed to this machine by
name. It holds, in one process:

- `/api/chat/*`: anonymous customer chat. No login and no customer id: a customer becomes
  known to the chat only by passing the identity check inside it. A reply is streamed as
  server-sent events while the model writes it. Opening a chat starts loading the model in
  the background, so it is ready by the time the customer has typed.
- the agent (`conversation.py`), the mock customer API in process (its rules: identity,
  ownership, confirmation), and keyword search with the reranker.
- the recorder: every turn and every step of it, into the `app` tables (`appstore.py`).
- `/api/admin/*`: a login (argon2 password hashes, an httpOnly session cookie `cg_admin`)
  and read-only routes over the record and the mock customers. Personal details are shown
  to the admin: the customers are invented.
- `/api/voice` and `/api/chat/sessions/{id}/voice/*`: speech to text and text to speech
  on the text chat (not the design's voice channel), over
  `voice.py`. A recording comes back as text and nothing more: the web app shows the
  transcript and sends it through the message route, so a spoken turn is recorded exactly
  as a typed one. A reply is spoken by asking for a WAV of its text. Nothing said is kept
  or logged. With a tool or a model file missing the app runs without voice, and these
  routes say so. Speech is heard by whisper-server, kept running with the model loaded: it
  is started when a chat is opened or `POST /api/voice/warm` is called (neither waits for
  it), stopped after `--whisper-idle-minutes` with no recording, and stopped with the app.

`create-admin` asks for the password at a prompt. It is never taken from a file, an
argument or the environment, and only its argon2 hash is stored.
"""

import argparse
import asyncio
import datetime as dt
import getpass
import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import sqlalchemy as sa
import uvicorn
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from chihozhwagroup import db, voice
from chihozhwagroup.api import invalid_request
from chihozhwagroup.appstore import Store
from chihozhwagroup.conversation import GREETING, Assistant, ChatState, TurnResult

LOCAL_HOSTS = ("127.0.0.1", "localhost")
PORT = 8770
COOKIE = "cg_admin"
ADMIN_SESSION = dt.timedelta(hours=12)
# Chats held in memory; one dropped is read back from the database when it is next used.
MAX_CHATS = 500
MIN_PASSWORD = 12
# Failed logins allowed for one email in a window, before the next are refused. Counted by
# email only: behind the web app's proxy every client has the proxy's address, so a count
# by address would let anyone lock every admin out. The app listens on loopback only.
LOGIN_FAILURES, LOGIN_WINDOW_S = 10, 900
# Voice requests handled at once, on threads of their own: four of either kind,
# transcribing or speaking, from one shared count, the rest waiting their turn inside.
# A fifth is refused at once, so four recordings waiting to be heard also turn away a
# reply to be read aloud until one of them ends.
VOICE_THREADS = 4


UNREADABLE = "Text may not hold a NUL character."


class NewMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def no_nul(cls, text: str) -> str:
        # PostgreSQL cannot store a NUL in text or JSONB: a message holding one would make
        # the turn impossible to save. Half of a surrogate pair, which it cannot store
        # either, never gets this far: it is not a string to Pydantic.
        if "\x00" in text:
            raise ValueError(UNREADABLE)
        return text


class Decision(BaseModel):
    approve: bool


class ToSpeak(BaseModel):
    text: str = Field(min_length=1, max_length=voice.MAX_SPEAK_CHARACTERS)


class Login(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=1024)

    @field_validator("email", "password")
    @classmethod
    def no_nul(cls, text: str) -> str:
        # An email holding one cannot be looked up: PostgreSQL text holds no NUL.
        if "\x00" in text:
            raise ValueError(UNREADABLE)
        return text


class NotSignedIn(Exception):
    """An admin route asked for with no valid session cookie."""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# The status each kind of voice error is answered with.
VOICE_STATUS: dict[type[voice.VoiceError], int] = {
    voice.TooLarge: 413,
    voice.Busy: 429,
    voice.Unreadable: 422,
    voice.NotSetUp: 503,
    voice.Failed: 500,
}


def voice_status_of(error: voice.VoiceError) -> int:
    """The status of a voice error, from the nearest kind of it that has one: a new kind, or
    a `VoiceError` of no kind, is still answered in the app's shape."""
    return next((VOICE_STATUS[kind] for kind in type(error).__mro__ if kind in VOICE_STATUS), 500)


async def body_up_to(request: Request, limit: int) -> bytes | None:
    """The request's body, or None when it is longer than `limit`. A body that says it is
    longer is not read, and one that turns out to be is not read past the limit."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        return None
    body = bytearray()
    async for piece in request.stream():
        body += piece
        if len(body) > limit:
            return None
    return bytes(body)


class Chats:
    """The chats in use, kept in memory, read from the database when not there."""

    def __init__(self, store: Store, assistant: Assistant) -> None:
        self.store, self.assistant = store, assistant
        self.held: OrderedDict[str, ChatState] = OrderedDict()
        self.lock = threading.Lock()

    def add(self, session_id: str, chat: ChatState) -> None:
        with self.lock:
            self.held[session_id] = chat
            self._trim()

    def _trim(self) -> None:
        """Drop the least recently used chats past `MAX_CHATS`, never one whose lock is held:
        a turn or a decision on it is running, and a copy read back from the database
        meanwhile would be a second chat for the same session. The caller holds `lock`."""
        for session_id in list(self.held):
            if len(self.held) <= MAX_CHATS:
                return
            if not self.held[session_id].lock.locked():
                del self.held[session_id]

    def hold(self, session_id: str, chat: ChatState) -> bool:
        """Whether `chat` is the one held for the session, putting it back if it was
        dropped in the meantime. False when another copy is held: use that one instead.
        Called with `chat.lock` held, so it cannot be dropped after this."""
        with self.lock:
            current = self.held.setdefault(session_id, chat)
            self.held.move_to_end(session_id)
            self._trim()
            return current is chat

    def get(self, session_id: str) -> ChatState | None:
        with self.lock:
            chat = self.held.get(session_id)
            if chat is not None:
                self.held.move_to_end(session_id)
                return chat
        row = self.store.chat(session_id)
        if row is None:
            return None
        chat = ChatState(
            messages=list(row["model_messages"]) or self.assistant.new_chat().messages,
            customer_id=row["customer_id"],
            customer_name=row["customer_name"],
            identity_failures=row["identity_failures"],
            handed_to=row["handed_to"],
            pending={
                item["confirmation_id"]: item["summary"] for item in self.store.pending(session_id)
            },
            looked_up=self.store.tools_used(session_id),
        )
        with self.lock:
            # Another request may have read it at the same time: keep the first.
            chat = self.held.setdefault(session_id, chat)
            self._trim()
        return chat


def create_app(
    store: Store,
    assistant: Assistant,
    *,
    hosts: tuple[str, ...] | None = LOCAL_HOSTS,
    secure_cookie: bool = False,
    world: sa.Engine | None = None,
    names: dict[str, str] | None = None,
    speech: voice.Voice | None = None,
    about: dict[str, Any] | None = None,
) -> FastAPI:
    """The app over one store, one agent and, for the admin's customer pages, the engine
    of the mock world. Without `speech` the voice routes answer that voice is not set up."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        # The speech engine is a process of its own: it goes when the app does.
        if speech is not None:
            speech.close()

    app = FastAPI(
        title="Chihozhwa Group support app", docs_url=None, redoc_url=None, lifespan=lifespan
    )
    app.add_exception_handler(RequestValidationError, invalid_request)
    if hosts is not None:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    chats = Chats(store, assistant)
    names = names or {}
    hasher = PasswordHasher()
    # A hash to verify against when the email is unknown, so that the answer takes as
    # long as for a known one.
    stand_in = hasher.hash(secrets.token_urlsafe(16))
    failures: dict[str, list[float]] = {}
    failures_lock = threading.Lock()

    def refuse(http: int, code: str, message: str, **more: Any) -> JSONResponse:
        return JSONResponse({"error": code, "message": message, **more}, status_code=http)

    def warm() -> None:
        threading.Thread(target=assistant.warm, daemon=True).start()
        warm_voice()

    def warm_voice() -> bool:
        """Start the speech engine on a thread of its own, so nothing waits for it. Whether
        there is one to start."""
        if speech is None or speech.server is None:
            return False
        threading.Thread(target=speech.warm, daemon=True).start()
        return True

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        # What is served, so a measurement can record it: the commit, the chat model, the
        # speech engine's version and model file.
        return {"status": "ok", **(about or {})}

    # Customer chat

    @app.post("/api/chat/sessions")
    def open_chat() -> JSONResponse:
        session_id = secrets.token_urlsafe(16)
        chat = assistant.new_chat()
        created = store.open_chat(session_id, GREETING, assistant.settings())
        store.update_chat(session_id, model_messages=chat.messages)
        chats.add(session_id, chat)
        warm()
        return JSONResponse(
            {"session_id": session_id, "greeting": GREETING, "created_at": created.isoformat()}
        )

    @app.get("/api/chat/sessions/{session_id}")
    def read_chat(session_id: str) -> JSONResponse:
        chat = chats.get(session_id)
        if chat is None:
            return refuse(404, "session_not_found", "There is no such chat.")
        return JSONResponse(
            {
                "session_id": session_id,
                "messages": store.messages(session_id),
                "verified": chat.verified,
                "pending": store.pending(session_id),
            }
        )

    def save_turn(
        session_id: str, chat: ChatState, text: str, result: TurnResult, was_verified: bool
    ) -> int:
        """The turn, its steps, the changes it left waiting and the chat's state after it,
        in one transaction."""
        values: dict[str, Any] = {
            "model_messages": chat.messages,
            "identity_failures": chat.identity_failures,
            "customer_id": chat.customer_id,
            "customer_name": chat.customer_name,
            "handed_to": chat.handed_to,
        }
        if chat.verified and not was_verified:
            values["verified_at"] = dt.datetime.now(dt.UTC)
        return store.record_turn(
            session_id,
            {
                "kind": "customer",
                "customer_text": text,
                "reply": result.reply,
                "decision": result.decision,
                "handed_to": result.handed_to,
                "flags": result.flags,
                "timings": result.timings,
            },
            [step.as_row() for step in result.steps],
            chat_values=values,
            new_pending=result.new_pending,
        )

    @app.post("/api/chat/sessions/{session_id}/messages", response_model=None)
    async def send(session_id: str, body: NewMessage) -> Response:
        chat = await asyncio.to_thread(chats.get, session_id)
        if chat is None:
            return refuse(404, "session_not_found", "There is no such chat.")
        if not chat.lock.acquire(blocking=False):
            return refuse(409, "turn_in_progress", "Wait for the reply to the last message.")
        if not chats.hold(session_id, chat):
            chat.lock.release()
            return refuse(409, "turn_in_progress", "Wait for the reply to the last message.")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def emit(event: str, data: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event, data))

        def run() -> None:
            before = chat.snapshot()
            try:
                was_verified = chat.verified
                result = assistant.turn(chat, body.text, emit)
                turn_id = save_turn(session_id, chat, body.text, result, was_verified)
                if result.action == "error":
                    emit("error", {"message": result.reply, "turn_id": turn_id})
                else:
                    emit(
                        "done",
                        {
                            "turn_id": turn_id,
                            "reply": result.reply,
                            "action": result.action,
                            "handed_to": result.handed_to,
                            "verified": chat.verified,
                            "pending": [
                                {"confirmation_id": cid, "summary": summary}
                                for cid, summary in chat.pending.items()
                            ],
                        },
                    )
            except Exception as error:  # noqa: BLE001 - the stream must always end
                # Nothing of the turn was kept, so the chat in memory goes back to where it
                # was: a turn kept in memory and not in the database would be sent to the
                # model with every later message, and a restart would lose it.
                chat.restore(before)
                emit("error", {"message": "Something went wrong. Please try again."})
                # The error's type only: its text can hold what the customer wrote.
                print(f"turn failed in {session_id}: {type(error).__name__}", flush=True)
            finally:
                chat.lock.release()
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, run)

        async def events() -> AsyncIterator[str]:
            while (item := await queue.get()) is not None:
                yield sse(*item)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/sessions/{session_id}/confirmations/{confirmation_id}")
    def confirm(session_id: str, confirmation_id: str, body: Decision) -> JSONResponse:
        """The customer's own yes or no to a change. The agent has no way to this."""
        chat = chats.get(session_id)
        if chat is None:
            return refuse(404, "session_not_found", "There is no such chat.")
        known = store.confirmation(session_id, confirmation_id)
        if known is None:
            return refuse(404, "confirmation_not_found", "No such change waits here.")
        if known["decided"] is not None:
            return refuse(
                409,
                "already_decided",
                f"This change is {known['decided']}.",
                status="already_decided",
                decided=known["decided"],
            )
        # After any turn in progress: the agent may be asking about this change.
        with chat.lock:
            if not chats.hold(session_id, chat):
                return refuse(409, "turn_in_progress", "Try again in a moment.")
            started = time.perf_counter()
            before = chat.snapshot()
            status, answer, reply, step = assistant.decide(chat, confirmation_id, body.approve)
            word = "Confirmed" if body.approve else "Declined"
            outcome = str(answer.get("status") or "unknown")
            try:
                store.record_turn(
                    session_id,
                    {
                        "kind": "confirmation",
                        "customer_text": f"{word}: {known['summary']}",
                        "reply": reply,
                        "decision": f"change_{answer.get('status') or 'refused'}",
                        "flags": [],
                        "timings": {"turn_ms": round((time.perf_counter() - started) * 1000)},
                    },
                    [step.as_row()],
                    chat_values={"model_messages": chat.messages},
                    decided=(confirmation_id, outcome) if status in (200, 409) else None,
                )
            except Exception as error:  # noqa: BLE001 - always answer
                # Nothing of it was kept: the chat goes back to how the database has it. The
                # change itself may have been made by the account API; the card says so.
                chat.restore(before)
                print(f"confirmation not saved in {session_id}: {type(error).__name__}", flush=True)
                return refuse(500, "not_saved", "Your answer was sent but could not be saved.")
        return JSONResponse(
            {"status": answer.get("status") or answer.get("error") or "refused", "reply": reply},
            status_code=200 if status in (200, 409) else status,
        )

    # Voice

    def voice_ready() -> dict[str, bool]:
        """Whether speech to text and text to speech can work now, looked up each time:
        the model files are on a drive that can be taken away."""
        try:
            found = speech.availability() if speech is not None else {}
        except Exception:  # noqa: BLE001 - this never fails: voice is then not there
            found = {}
        return {key: bool(found.get(key)) for key in ("speech_to_text", "text_to_speech")}

    def voice_refused(error: Exception) -> JSONResponse:
        if isinstance(error, voice.VoiceError):
            return refuse(voice_status_of(error), error.code, error.message)
        # The error's type only: its text can hold what the customer said.
        print(f"voice failed: {type(error).__name__}", flush=True)
        return refuse(500, "voice_failed", "Something went wrong. Please try again.")

    not_set_up = voice.NotSetUp("voice_not_set_up", "Voice is not set up here.")
    # A recording or a text can wait up to `voice.WAIT_S` for its turn and then hold a tool
    # for over a minute. It does so on these threads, never on those the chat and admin
    # routes hand their work to, and a request with no thread free is refused, not queued.
    voice_threads = ThreadPoolExecutor(VOICE_THREADS, thread_name_prefix="voice")
    voice_slots = threading.BoundedSemaphore(VOICE_THREADS)

    async def on_voice_thread(work: Callable[..., Any], *arguments: Any) -> Any:
        if not voice_slots.acquire(blocking=False):
            raise voice.Busy("voice_busy", "Voice is busy. Please try again.")
        try:
            running = voice_threads.submit(work, *arguments)
        except BaseException:
            voice_slots.release()
            raise
        # Given back when the work ends, not when the request does: a customer who goes
        # away does not stop a tool that is running.
        running.add_done_callback(lambda _: voice_slots.release())
        return await asyncio.wrap_future(running)

    @app.get("/api/voice")
    def voice_status() -> dict[str, Any]:
        ready = voice_ready()
        return {
            "available": ready["speech_to_text"] and ready["text_to_speech"],
            **ready,
            "max_audio_seconds": voice.MAX_AUDIO_SECONDS,
            "max_speak_characters": voice.MAX_SPEAK_CHARACTERS,
        }

    @app.post("/api/voice/warm", status_code=202)
    def voice_warm() -> dict[str, bool]:
        """Start the speech engine now, if it is not running, without waiting for it: the
        web app calls this when the customer opens voice."""
        return {"warming": voice_ready()["speech_to_text"] and warm_voice()}

    @app.post("/api/chat/sessions/{session_id}/voice/transcribe")
    async def transcribe(session_id: str, request: Request) -> JSONResponse:
        """A recording as text. The text is not sent to the agent and not kept: the web
        app shows it and sends it as a message."""
        if await asyncio.to_thread(chats.get, session_id) is None:
            return refuse(404, "session_not_found", "There is no such chat.")
        if speech is None or not voice_ready()["speech_to_text"]:
            return voice_refused(not_set_up)
        audio = await body_up_to(request, voice.MAX_AUDIO_BYTES)
        if audio is None:
            return voice_refused(voice.TooLarge("audio_too_large", "The recording is too large."))
        try:
            heard = await on_voice_thread(
                speech.transcribe, audio, request.headers.get("content-type", "")
            )
        except Exception as error:  # noqa: BLE001 - always answer in the app's shape
            return voice_refused(error)
        return JSONResponse({"text": heard["text"], "seconds": heard["seconds"]})

    @app.post("/api/chat/sessions/{session_id}/voice/speak", response_model=None)
    async def speak(session_id: str, body: ToSpeak) -> Response:
        """A WAV of the text, for the web app to play a reply a sentence at a time."""
        if await asyncio.to_thread(chats.get, session_id) is None:
            return refuse(404, "session_not_found", "There is no such chat.")
        if speech is None or not voice_ready()["text_to_speech"]:
            return voice_refused(not_set_up)
        try:
            spoken = await on_voice_thread(speech.speak, body.text)
        except Exception as error:  # noqa: BLE001 - always answer in the app's shape
            return voice_refused(error)
        return Response(spoken, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    # Admin

    def admin_of(request: Request) -> dict[str, Any] | None:
        token = request.cookies.get(COOKIE)
        return store.admin_for(token_hash(token)) if token else None

    def require_admin(request: Request) -> dict[str, Any]:
        admin = admin_of(request)
        if admin is None:
            raise NotSignedIn
        return admin

    Admin = Annotated[dict[str, Any], Depends(require_admin)]

    @app.exception_handler(NotSignedIn)
    def not_signed_in(request: Request, error: NotSignedIn) -> JSONResponse:
        return refuse(401, "not_signed_in", "Sign in as an admin.")

    def throttled(keys: list[str]) -> bool:
        now = time.monotonic()
        with failures_lock:
            over = False
            for key in keys:
                recent = [at for at in failures.get(key, []) if now - at < LOGIN_WINDOW_S]
                failures[key] = recent
                over = over or len(recent) >= LOGIN_FAILURES
            return over

    def failed(keys: list[str]) -> None:
        with failures_lock:
            for key in keys:
                failures.setdefault(key, []).append(time.monotonic())

    @app.post("/api/admin/login")
    def login(body: Login, request: Request) -> JSONResponse:
        keys = [f"email:{body.email.strip().casefold()}"]
        if throttled(keys):
            return refuse(429, "too_many_attempts", "Too many failed sign-ins. Try again later.")
        admin = store.admin_by_email(body.email)
        try:
            hasher.verify(admin["password_hash"] if admin else stand_in, body.password)
            ok = admin is not None
        except VerificationError, InvalidHashError:
            ok = False
        if not ok or admin is None:
            failed(keys)
            return refuse(401, "wrong_credentials", "The email or password is wrong.")
        token = secrets.token_urlsafe(32)
        store.open_admin_session(int(admin["id"]), token_hash(token), ADMIN_SESSION)
        response = JSONResponse({"id": admin["id"], "email": admin["email"]})
        response.set_cookie(
            COOKIE,
            token,
            max_age=int(ADMIN_SESSION.total_seconds()),
            httponly=True,
            samesite="strict",
            secure=secure_cookie,
            path="/",
        )
        return response

    @app.post("/api/admin/logout")
    def logout(request: Request) -> JSONResponse:
        token = request.cookies.get(COOKIE)
        if token:
            store.close_admin_session(token_hash(token))
        response = JSONResponse({"status": "signed_out"})
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.get("/api/admin/me")
    def me(admin: Admin) -> dict[str, Any]:
        return admin

    @app.get("/api/admin/stats")
    def stats(admin: Admin) -> dict[str, Any]:
        return store.stats()

    @app.get("/api/admin/conversations")
    def conversations(
        admin: Admin,
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        q: str | None = Query(None, max_length=200),
        flag: str | None = Query(None, max_length=100),
        decision: str | None = Query(None, max_length=100),
    ) -> dict[str, Any]:
        return store.conversations(limit, offset, q=q, flag=flag, decision=decision)

    @app.get("/api/admin/conversations/{session_id}")
    def conversation(session_id: str, admin: Admin) -> JSONResponse:
        found = store.conversation(session_id)
        if found is None:
            return refuse(404, "conversation_not_found", "There is no such conversation.")
        return JSONResponse(found)

    @app.get("/api/admin/customers")
    def customers(
        admin: Admin,
        q: str | None = Query(None, max_length=200),
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ) -> JSONResponse:
        if world is None:
            return refuse(503, "no_world", "The mock world is not connected.")
        return JSONResponse(list_customers(world, q, limit, offset, names))

    @app.get("/api/admin/customers/{customer_id}")
    def customer(customer_id: str, admin: Admin) -> JSONResponse:
        if world is None:
            return refuse(503, "no_world", "The mock world is not connected.")
        found = one_customer(world, customer_id, names)
        if found is None:
            return refuse(404, "customer_not_found", "There is no such customer.")
        return JSONResponse(found)

    return app


# The mock customers, for the admin playing one


def plain(value: Any) -> Any:
    return value.isoformat() if isinstance(value, dt.date | dt.datetime) else value


def plain_row(row: Any) -> dict[str, Any]:
    return {key: plain(value) for key, value in row._mapping.items()}


def money(pence: int) -> str:
    return f"£{pence / 100:,.2f}"


def town_name(town_id: str) -> str:
    """ "town-newcastle-upon-tyne" as "Newcastle Upon Tyne", for a reader."""
    return town_id.removeprefix("town-").replace("-", " ").title()


def list_customers(
    engine: sa.Engine, q: str | None, limit: int, offset: int, names: dict[str, str]
) -> dict[str, Any]:
    """A page of the mock customers: who they are and what the identity check asks for."""
    customers, lines, broadband = db.customers, db.mobile_lines, db.broadband_services
    where = []
    if q and q.strip():
        like = "%" + re.sub(r"([\\%_])", r"\\\1", q.strip()) + "%"
        where.append(
            sa.or_(
                customers.c.customer_id.ilike(like),
                customers.c.full_name.ilike(like),
                customers.c.email.ilike(like),
                customers.c.billing_postcode.ilike(like),
                sa.exists().where(
                    (lines.c.customer_id == customers.c.customer_id)
                    & lines.c.phone_number.ilike(like)
                ),
            )
        )
    first_line = (
        sa.select(lines.c.phone_number, lines.c.plan_id)
        .where(lines.c.customer_id == customers.c.customer_id)
        .order_by(lines.c.line_id)
        .limit(1)
        .lateral()
    )
    first_broadband = (
        sa.select(broadband.c.plan_id)
        .where(broadband.c.customer_id == customers.c.customer_id)
        .order_by(broadband.c.service_id)
        .limit(1)
        .scalar_subquery()
    )
    with engine.connect() as connection:
        total = connection.execute(
            sa.select(sa.func.count()).select_from(customers).where(*where)
        ).scalar_one()
        rows = connection.execute(
            sa.select(
                customers.c.customer_id,
                customers.c.full_name,
                customers.c.date_of_birth,
                customers.c.billing_postcode,
                customers.c.email,
                first_line.c.phone_number,
                first_line.c.plan_id,
                first_broadband.label("broadband_plan_id"),
            )
            .select_from(customers.outerjoin(first_line, sa.true()))
            .where(*where)
            .order_by(customers.c.customer_id)
            .limit(limit)
            .offset(offset)
        ).all()
    items = []
    for row in rows:
        plan = row.plan_id or row.broadband_plan_id
        items.append(
            {
                "id": row.customer_id,
                "full_name": row.full_name,
                "date_of_birth": row.date_of_birth.isoformat(),
                "postcode": row.billing_postcode,
                "phone": row.phone_number,
                "plan": names.get(plan, plan) if plan else None,
                "email": row.email,
            }
        )
    return {"total": total, "limit": limit, "offset": offset, "items": items}


def one_customer(
    engine: sa.Engine, customer_id: str, names: dict[str, str]
) -> dict[str, Any] | None:
    """One mock customer with their lines, broadband and last bills."""
    with engine.connect() as connection:
        found = connection.execute(
            sa.select(db.customers).where(db.customers.c.customer_id == customer_id)
        ).first()
        if found is None:
            return None
        lines = connection.execute(
            sa.select(db.mobile_lines)
            .where(db.mobile_lines.c.customer_id == customer_id)
            .order_by(db.mobile_lines.c.line_id)
        ).all()
        broadband = connection.execute(
            sa.select(db.broadband_services)
            .where(db.broadband_services.c.customer_id == customer_id)
            .order_by(db.broadband_services.c.service_id)
        ).all()
        bills = connection.execute(
            sa.select(db.bills)
            .where(db.bills.c.customer_id == customer_id)
            .order_by(db.bills.c.bill_date.desc())
            .limit(3)
        ).all()
    plan = lines[0].plan_id if lines else broadband[0].plan_id if broadband else None
    return {
        "id": customer_id,
        "full_name": found.full_name,
        "date_of_birth": found.date_of_birth.isoformat(),
        "postcode": found.billing_postcode,
        "phone": lines[0].phone_number if lines else None,
        "plan": names.get(plan, plan) if plan else None,
        "email": found.email,
        "address": f"{town_name(found.town_id)}, {found.billing_postcode}",
        "lines": [
            {
                "id": line.line_id,
                "number": line.phone_number,
                "plan": names.get(line.plan_id, line.plan_id),
                "status": line.status,
                "roaming": line.roaming_enabled,
            }
            for line in lines
        ],
        "broadband": [
            {
                "id": service.service_id,
                "plan": names.get(service.plan_id, service.plan_id),
                "status": service.status,
            }
            for service in broadband
        ],
        "recent_bills": [
            {
                "id": bill.bill_id,
                "issued_on": bill.bill_date.isoformat(),
                "amount": money(bill.total_pence),
                "amount_pence": bill.total_pence,
                "status": bill.status,
            }
            for bill in bills
        ],
        "note": "Invented customer: these details are for playing the customer in a test.",
    }


def plan_names(areas: list[Any]) -> dict[str, str]:
    """Each mobile and broadband plan's id with its name, from the facts."""
    return {
        plan.id: plan.name
        for facts in areas
        for plan in [*(facts.plans or []), *(facts.broadband_plans or [])]
    }


# Building and running it


def staffed_clock(areas: list[Any], now: dt.datetime) -> Callable[[], tuple[bool, str | None]]:
    """Whether people are at work at the mock world's time, and the callback line when not,
    from the facts' staffed hours, as the mock API works it out."""
    parameters = next(
        policy.parameters
        for facts in areas
        for policy in facts.policies
        if policy.id == "staffed-hours"
    )
    opens, closes = int(parameters["opens_hour"]), int(parameters["closes_hour"])
    callback = int(parameters["callback_by_hour"])

    def staffed() -> tuple[bool, str | None]:
        open_now = now.weekday() != 6 and opens <= now.hour < closes
        return open_now, None if open_now else (
            f"A person will call back by {callback}:00 the next staffed morning."
        )

    return staffed


def load_models(assistant: Assistant, speech: voice.Voice | None) -> None:
    """Load the chat model with its instructions read, and start the speech engine, before
    the app takes a request, so the first customer does not wait for either. The chat model
    is needed: without it this stops `serve`. Voice is not: the app runs without it."""
    started = time.perf_counter()
    print(f"Loading {assistant.client.model} and reading Izwi's instructions...", flush=True)
    assistant.warm(every_s=0)
    if not assistant.warmed():
        raise SystemExit(
            f"Could not load {assistant.client.model}. Is Ollama running, and is the model pulled?"
        )
    print(f"Chat model ready in {time.perf_counter() - started:.1f} s.", flush=True)
    if speech is None or speech.server is None or not speech.availability()["speech_to_text"]:
        return
    started = time.perf_counter()
    print("Starting the speech engine...", flush=True)
    if speech.warm():
        print(f"Speech engine ready in {time.perf_counter() - started:.1f} s.", flush=True)
    else:
        print(
            "The speech engine did not start now; it is tried again when a chat opens.",
            flush=True,
        )


def build(args: argparse.Namespace, *, load: bool = False) -> FastAPI:
    """The app as `serve` runs it: the database migrated, the world API in process. With
    `load`, the models are loaded before this returns."""
    from chihozhwagroup import config
    from chihozhwagroup.assembly import assemble

    url = config.database_url()
    built = assemble(url, args.facts, args.model, args.base_url, args.rerank)
    engine = db.make_engine(url, schema="app")
    speech = voice.Voice(
        args.whisper_model,
        args.piper_voice,
        server=voice.WhisperServer(args.whisper_model, idle_s=args.whisper_idle_minutes * 60),
    )
    if load:
        load_models(built.assistant, speech)
    return create_app(
        Store(engine),
        built.assistant,
        world=engine,
        names=plan_names(built.areas),
        speech=speech,
        about=served(args),
    )


def served(args: argparse.Namespace) -> dict[str, Any]:
    """What `/api/health` says is served: the commit of this code (marked `-changed` when
    files differ from it), the chat model, and the speech engine's version and model file."""
    from chihozhwagroup import provenance

    model = Path(args.whisper_model)
    return {
        "commit": provenance.commit(),
        "chat_model": args.model,
        "speech_engine": voice.engine_version(),
        "whisper_model": str(model),
        "whisper_model_sha256": provenance.file_hash(model) if model.is_file() else None,
        "piper_voice": str(args.piper_voice),
    }


def create_admin(email: str, reset: bool) -> None:
    from chihozhwagroup import config

    url = config.database_url()
    db.migrate(url)
    store = Store(db.make_engine(url, schema="app"))
    known = store.admin_by_email(email)
    if known and not reset:
        raise SystemExit(f"{email} is an admin already. Give --reset to set a new password.")
    if not known and reset:
        raise SystemExit(f"{email} is not an admin.")
    password = getpass.getpass("Password: ")
    if len(password) < MIN_PASSWORD:
        raise SystemExit(f"The password must have at least {MIN_PASSWORD} characters.")
    if getpass.getpass("Again: ") != password:
        raise SystemExit("The two passwords differ.")
    hashed = PasswordHasher().hash(password)
    if known:
        store.set_admin_password(email, hashed)
        print(f"New password set for {email}.")
    else:
        store.add_admin(email, hashed)
        print(f"Admin {email} created.")


def whisper_model_default() -> str:
    """The model file `serve` reads: `CHIHOZHWA_WHISPER_MODEL` where it is set, so the model
    can sit on the internal disk while the rest of the data is on the external drive."""
    from chihozhwagroup.config import Settings

    return Settings().whisper_model or "data/models/whisper/ggml-small.bin"


def main(argv: list[str] | None = None) -> None:
    from chihozhwagroup.config import data_path

    parser = argparse.ArgumentParser(description="The Chihozhwa Group support app's back end.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="serve the app on this machine")
    serve.add_argument("--port", type=int, default=PORT)
    serve.add_argument("--base-url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    serve.add_argument("--model", default="qwen3:8b")
    serve.add_argument("--facts", type=data_path, default="facts")
    serve.add_argument("--rerank", type=data_path, default="data/models/ms-marco-MiniLM-L6-v2")
    serve.add_argument(
        "--whisper-model",
        type=data_path,
        default=whisper_model_default(),
        help="the Whisper model file; CHIHOZHWA_WHISPER_MODEL in the environment or .env",
    )
    serve.add_argument(
        "--whisper-idle-minutes",
        type=float,
        default=30,
        help="stop the speech engine after this long with no chat opened and no recording heard",
    )
    serve.add_argument(
        "--piper-voice", type=data_path, default="data/models/piper/en_GB-alba-medium.onnx"
    )
    admin = commands.add_parser("create-admin", help="add an admin, or --reset a password")
    admin.add_argument("--email", required=True)
    admin.add_argument("--reset", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "create-admin":
        create_admin(args.email, args.reset)
        return
    if not args.rerank.is_dir():
        raise SystemExit(f"{args.rerank} is not a folder, so there is no reranker to load.")
    # The app runs without voice: its routes then say that voice is not set up.
    missing = voice.Voice(
        args.whisper_model, args.piper_voice, server=voice.WhisperServer(args.whisper_model)
    ).availability()["missing"]
    if missing:
        print(f"Voice is not set up. Missing: {', '.join(missing)}.", flush=True)
    # Loopback only: there is no TLS here, and the process holds the harness key.
    uvicorn.run(build(args, load=True), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
