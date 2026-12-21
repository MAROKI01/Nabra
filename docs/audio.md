# Voice recording and offline speech recognition

Browser recording uses MediaRecorder and a local playback URL. It automatically stops at approximately 29.5 seconds to keep encoder overhead below the 30-second server limit, releases microphone tracks and permits preview, discard, or transcription. The transcript is appended to the editable review field. Audio upload remains available. The backend runs the Darija-specialized fihrIA-ASR model by default and serializes speech inference. Whisper-tiny can be selected explicitly. Both use only local model assets.

Run the one-time provisioning command from the root:

~~~bash
python3.12 scripts/download_whisper.py
python3.12 scripts/download_darija_asr.py
docker compose up -d --build --wait --wait-timeout 150
~~~

The verification clip is the public-domain Arabic greeting by TwoThirty on [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:%D8%A7%D9%84%D8%B3%D9%84%D8%A7%D9%85_%D8%B9%D9%84%D9%8A%D9%83%D9%85.ogg). Download it locally as salam.ogg. It is used only as a test fixture, and is not part of the sentiment dataset.

With the server running, install FFmpeg and the backend requirements for the HTTP test. The client converts the clip into six audio formats in a temporary directory:

~~~bash
python tests/verify_audio.py --sample /path/to/salam.ogg
python tests/verify_container.py
~~~

To verify the compiled recording lifecycle with controlled microphone events and real audio, build the frontend and run the following using Node 18+ and jsdom:

~~~bash
(cd frontend && npm ci && npm run build)
npm install --prefix /tmp/nabra-recording-test jsdom@24.1.3
ffmpeg -i /path/to/salam.ogg -c:a libopus /tmp/salam.webm
NODE_PATH=/tmp/nabra-recording-test/node_modules node tests/verify_recording.cjs /tmp/salam.webm
~~~

The controlled microphone test checks start, manual and automatic stop, preview, discard, track cleanup, permission denial, successful offline transcription and subsequent prediction. The live browser UI was inspected at desktop and phone widths. Physical microphone capture and Darija transcription quality depend on the actual device and speaker, and should be checked during the demo.

The existing silence check rejects near-silent recordings. Speech recognition models can still hallucinate words from non-speech sounds, as observed with the original Whisper-tiny model during regression testing. Review and edit the transcript before analyzing.

## Darija accuracy upgrade

The default recognizer is now [fihrIA-ASR-0.6B-GGUF](https://huggingface.co/fihriaLab/fihrIA-ASR-0.6B-GGUF) (Apache-2.0), using Q4_K_M and its matching BF16 audio projector. The model was trained specifically for Moroccan Darija and code-switching. Model revision 9214202587e33a5d26772567df96ab529b5e5343, llama.cpp b13572. Both are provisioned and verified by scripts/download_darija_asr.py. Whisper-tiny remains available via NABRA_ASR=whisper. The API shape and frontend recording workflow are preserved.

~~~bash
python3.12 scripts/download_darija_asr.py
docker compose up -d --build --wait --wait-timeout 150
~~~

The local comparison used the model-card sample and five public clips (train rows 0–4) from [anassdabaghi/tts_darija](https://huggingface.co/datasets/anassdabaghi/tts_darija), whose references are subtitles and may have imperfect alignment. These six clips are a small diagnostic sample, separate from the sentiment dataset and not an independent formal ASR benchmark. With NFKC normalization, lowercase, mark/punctuation removal and whitespace normalization, indicative character error was 62.96% for Whisper-tiny and 23.61% for fihrIA-ASR. The specialized decoder preserved the intended meaning on several previously garbled examples at 2.82–5.18 seconds per clip in the local comparison. It remains imperfect and transcripts must be checked before sentiment analysis.

Example regression (download the model-card sample.wav from the pinned revision; the independent clip is optional):

~~~bash
python tests/verify_darija.py --sample /path/to/sample.wav
~~~

The application returns only the first ASR output line, with language metadata and special tokens stripped. This avoids exposing the decoder's observed trailing generative chatter. Temporary PCM input files are automatically cleaned up, and speech model requests are serialized to keep CPU and memory bounded.
