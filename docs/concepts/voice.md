# Voice

!!! info "Status"
    Voice is a narrow, measured extension, not a full product ([design](../design.md),
    section 10). The plan is Whisper, Piper, Silero voice activity detection, barge-in,
    and sentence-by-sentence streaming, scored on word error rate by accent and on time
    to first audio. A recording transcribed into the text box, and a reply read aloud,
    are not that path. Nothing about voice has been measured: no figure for it appears
    anywhere in these documents. The narrowing recorded on 15 December (push-to-talk,
    silence judged by loudness, time to first audio left unmeasured) was withdrawn on
    17 December.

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

## How this project plans to do it

The design ([section 10](../design.md#10-voice)) fixes the plan and the targets before
anything is built:

- Whisper for speech-to-text, Piper for text-to-speech, Silero voice activity
  detection, barge-in, and sentence-by-sentence streaming into speech.
- Word error rate scored on accented and noisy speech, **reported by accent**, with no
  single target. The speech sets named are the full Common Voice English test split and
  the general clips of the AfriSpeech-200 test split, for local evaluation only, never
  committed and published only as scores. Neither has been used so far.
- Time to first audio: 1.5 seconds or less at the median, 3 seconds or less at the 95th
  percentile. Unmeasured.

The packages are already declared as an optional dependency group:

[`pyproject.toml`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/pyproject.toml) · `voice`

```toml
voice = [
    "jiwer>=4.0",
    "piper-tts>=1.8",
    "sounddevice>=0.5",
]
```

The rest of the agent's evidence suggests where voice will be hard: the text pipeline
already misses its 2-second first-token target (4.48 seconds at the 95th percentile on the
development baseline, without the search), so a voice reply cannot start sooner than the
text reply does. That is a reading of the text results, not a voice measurement.
