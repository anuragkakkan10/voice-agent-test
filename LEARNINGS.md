# Learnings

Non-obvious bugs and fixes found while building this project, and why the
current code looks the way it does because of them. Add to this whenever
a past change turns out to need correcting - the point is to stop the
same mistake from being reintroduced later.

## ADK Progressive SSE Streaming: partial events are already deltas, and the final event repeats them

`event.partial=True` events do **not** carry the full accumulated
response text - they carry just the new incremental chunk. (This is the
current default, `FeatureName.PROGRESSIVE_SSE_STREAMING`; diffing against
a running "already sent" length was only correct for the older,
non-default behavior.) Treating it as cumulative and diffing against a
running length corrupts the text - characters get dropped or duplicated,
worse whenever a `thought` part and an answer part interleave. On top of
that, ADK also emits one final `event.partial=False` event that repeats
the *entire* response again, for consumers that only want the aggregate.

Fix (`agent/wings_agent.py`): yield `part.text`
directly for every `partial=True` text part, skip `part.thought` parts
outright (reasoning should never be spoken/captioned), and skip the
final aggregated event entirely (only fall back to it if a turn produces
no partials at all).

## Vertex AI auth can silently fall back to Gemini Developer API key mode

`google.genai.Client()` resolves `vertexai`/`project`/`location` from the
`GOOGLE_GENAI_USE_VERTEXAI`/`GOOGLE_CLOUD_PROJECT`/`GOOGLE_CLOUD_LOCATION`
env vars only when they aren't passed explicitly - and ADK's `Gemini`
model wrapper never passes `vertexai=` itself, so it's entirely at the
mercy of whatever's in the process environment when the client is first
constructed. A stale env var, or `load_dotenv()` simply not overriding
one that's already set, is enough to silently fall back to "No API key
was provided" instead of using `gcloud` ADC credentials.

Fix: construct the model as `Gemini(model=..., client_kwargs={"vertexai":
True, "project": ..., "location": ...})` instead of a plain model string
on `Agent(model=...)` - makes the auth path explicit in code, immune to
whatever's sitting in the environment.

## `.env` needs `load_dotenv()` actually called, and resolved by path

Listing `python-dotenv` in `requirements.txt` does nothing by itself.
`app/config.py` calls `load_dotenv()` at import time, resolved relative
to the file's own location rather than relying on cwd-upward search - so
it loads correctly no matter which directory `uvicorn` is invoked from.

## A disconnecting client must close the STT stream, or the call deadlocks

`session.run()` does `asyncio.gather(self._recv_loop(),
self._transcript_loop())`. `_transcript_loop` only returns once the STT
stream closes. If `_recv_loop` just returns on a
`"websocket.disconnect"` message without closing the stream itself, the
gather never completes and the call hangs forever. Fix: `_recv_loop`
closes the STT stream before returning on disconnect.

## Mock catalog search must filter stopwords before scoring by substring

Scoring matches by raw substring containment lets single-letter/common
words ("a", "for", "under") match almost anywhere in the catalog text,
pulling irrelevant products above genuinely relevant ones. Fix: tokenize
both query and haystack into whole words and drop a short stopword list
before scoring.

## Non-streaming `synthesize_speech` wraps LINEAR16 output in a WAV header

Unlike the streaming TTS RPC (which returns headerless raw PCM), the
plain `synthesize_speech` call returns `audio_content` as a full WAV file
when `audio_encoding=LINEAR16`. Code that treats both as equivalent
headerless PCM plays back a corrupted/offset stream. Fix: strip the WAV
header (`wave.open(...).readframes(...)`) before caching audio
synthesized this way.
