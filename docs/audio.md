# Voice recording and offline Whisper

Browser recording uses MediaRecorder and a local playback URL. It automatically stops at approximately 29.5 seconds to keep encoder overhead below the 30-second server limit, releases microphone tracks and permits preview, discard, or transcription. The transcript is appended to the editable review field. Audio upload remains available. The backend lazily loads the pinned multilingual Whisper-tiny model from local safetensors and serializes speech inference. No cloud ASR request is made.

Run the one-time provisioning command from the root:

~~~bash
python3.12 scripts/download_whisper.py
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

The controlled microphone test checks start, manual and automatic stop, preview, discard, track cleanup, permission denial, successful Whisper transcription and subsequent prediction. The live browser UI was inspected at desktop and phone widths. Physical microphone capture and Darija transcription quality depend on the actual device and speaker, and should be checked during the demo.

The existing silence check rejects near-silent recordings. Whisper can still hallucinate words from other non-speech sounds, as observed with a synthetic tone during regression testing. Review and edit the transcript before analyzing.
