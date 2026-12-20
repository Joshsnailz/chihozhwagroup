# Voice

!!! info "Status"
    Voice is a narrow, measured extension, not a full product ([design](../design.md),
    section 10). Measured on 18 and 19 December: the word error rate of the app's speech
    engine on two public speech sets, and the server's part of the time to first audio.
    Silero voice activity detection and barge-in are built in the web app, uncommitted,
    with a code review asking for changes; they are not merged and not measured. Replies are not streamed
    sentence by sentence: the back end sends a reply only after its checks have read all
    of it. Results are in section 10 of the [evaluation report](../eval-report.md).

## The parts of a voice agent

**Speech-to-text** (STT, or speech recognition) turns the customer's audio into text.
*Whisper* is a family of open speech-recognition models; `whisper.cpp` and
`faster-whisper` are fast ways to run it on a laptop.

**Text-to-speech** (TTS) reads the reply aloud. *Piper* is a small, fast, open
text-to-speech engine with downloadable voices.

**Voice activity detection** (VAD) decides when someone is speaking and when they have
stopped, so the system knows when a turn has ended. *Silero VAD* is a small open model
for it.

**Barge-in** lets the customer interrupt: when they start speaking, the agent stops
talking.

**Sentence-by-sentence streaming** starts speaking the first sentence of the reply while
the model is still writing the rest, which cuts the wait before the first sound.

## How the back end runs Whisper

The transcription keeps the model loaded. `whisper-cli` reads the 488 MB model file from disk for every recording;
`whisper-server` reads it once and is then sent each recording over HTTP on
`127.0.0.1`. `serve` starts it, with the chat model loaded, before it takes a request; a
chat opened starts it again if it was stopped; it is stopped after 30 minutes with no chat
opened and nothing to transcribe, so the shared machine gets the memory back, and with the
app. How much time this saves has not been measured.

## How it is measured

**Word error rate** (WER) is the share of words a transcript gets wrong (substituted,
left out or added) against what was really said. `jiwer` is the Python library that
computes it. Recognition is much worse on some accents and in noise, so a single WER
hides the people it fails.

**Time to first audio** is the wait from the end of the customer's speech to the first
sound of the reply. It is the voice version of time to first token.

## How this project does it

The design ([section 10](../design.md#10-voice)) fixed the plan and the targets before
anything was built: Whisper for speech-to-text, Piper for text-to-speech, Silero voice
activity detection, barge-in, sentence-by-sentence streaming, word error rate reported
by accent with no single target, and time to first audio of 1.5 seconds or less at the
median and 3 seconds or less at the 95th percentile. Several things departed from it, all
recorded in section 10 of the design, among them: Common Voice 28.0 was used in place of 25.0, and AfriSpeech came
from an unofficial copy, because the official set's access was still pending.

Word error rate is measured with `scripts/measure_wer.py`, which reads each clip the
way the app reads a recording: `ffmpeg` to 16 kHz mono, the same silence gate, and the
same `whisper-server` with the same model file. The speech sets are read from local
folders, never committed.

| Speech set | Word error rate (95% interval over speakers) | Clips |
|---|---|---|
| Common Voice Scripted Speech 28.0 English, full test split | 17.3% (16.9 to 17.7) | 16,393 |
| AfriSpeech-200 test split, general clips, unofficial copy `evie-8/afrispeech-200` | 32.8% (30.9 to 34.9) | 2,712 |

Engine: whisper.cpp 1.9.5 `whisper-server`, `ggml-small` multilingual f16, English, its
default decoding (read afterwards from the same version, not recorded by the run); the
AfriSpeech copy at revision `cafdc16`, clips over 30 s read whole and included, and the
copy's pairing of audio and transcript not checked against the original. One run
each, text lower-cased with punctuation removed and numbers not spelt out; not
comparable with published Whisper or AfriSpeech figures. The two sets differ in
sentences, recording conditions and source, so the gap is not put down to accent. Rates
by accent, for groups of 30 or more speakers, are in the report. Noisy speech was not
measured.

Time to first audio at the server (back end at `d22f212`), from a finished recording sent
to the first sentence's sound file received: a median of 8.7 s and 14.7 s at the 95th
percentile (which rests on two of the eight questions), on
8 questions spoken by Piper, each the first turn of a new chat; one run on 18 December;
answers not scored. Not included: the browser's 0.7 s end-of-speech pause, the
microphone, playback, the web proxy and the network. Almost all of it is the
reply (a median of 8.3 s); transcription takes 0.33 s and speaking the first sentence
0.13 s. The targets for the whole channel are missed by this part alone, because the
reply is sent whole after its checks.

The packages are declared as an optional dependency group:

[`pyproject.toml`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/pyproject.toml) · `voice`

```toml
voice = [
    "jiwer>=4.0",
    "piper-tts>=1.8",
    "pyarrow==26.0.1",
    "sounddevice>=0.5",
]
```

`pyarrow` reads the AfriSpeech copy's parquet files (`scripts/extract_afrispeech_parquet.py`).
