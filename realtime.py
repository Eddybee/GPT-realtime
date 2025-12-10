"""
Simple Realtime Voice Assistant
- Speak into your microphone
- AI responds with voice
- See transcripts in the console
"""

import asyncio
import base64
import json
import os
import queue
import threading

import numpy as np
import sounddevice as sd
import websockets
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============ Configuration ============
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-12-17"

# Audio settings
SAMPLE_RATE = 24000  # 24kHz audio
CHUNK_SIZE = 1024    # Number of audio samples per chunk

# ============ Global State ============
# Queue to store microphone audio before sending to API
microphone_queue = queue.Queue()

# Buffer to store AI audio before playing through speakers
speaker_buffer = bytearray()
speaker_buffer_lock = threading.Lock()

# Track if AI is currently speaking (to prevent echo)
ai_speaking_state = False  # Can be: False, True, or "draining"

# Audio stream objects
microphone_stream = None
speaker_stream = None


# ============ Microphone Functions ============

def on_microphone_audio(audio_data, frames, time, status):
    """Called automatically when microphone captures audio"""
    if status:
        print(f"Mic status: {status}")
    
    # Convert audio from float32 to int16 format (required by API)
    audio_as_int16 = (audio_data[:, 0] * 32767).astype(np.int16)
    microphone_queue.put(audio_as_int16.tobytes())


def start_microphone():
    """Start capturing audio from microphone"""
    global microphone_stream
    microphone_stream = sd.InputStream(
        callback=on_microphone_audio,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SIZE,
        dtype=np.float32,
    )
    microphone_stream.start()
    print("🎤 Microphone started")


def stop_microphone():
    """Stop capturing audio from microphone"""
    global microphone_stream
    if microphone_stream is not None:
        microphone_stream.stop()
        microphone_stream.close()
        microphone_stream = None
    print("🎤 Microphone stopped")


# ============ Speaker Functions ============

def add_audio_to_speaker_buffer(audio_bytes: bytes):
    """Add AI audio to the playback buffer"""
    with speaker_buffer_lock:
        speaker_buffer.extend(audio_bytes)


def on_speaker_playback(output_buffer, frames, time, status):
    """Called automatically to play audio through speakers"""
    if status:
        print(f"Speaker status: {status}")

    # Calculate how much audio data we need
    bytes_needed = frames * 2  # int16 = 2 bytes per sample

    with speaker_buffer_lock:
        if len(speaker_buffer) >= bytes_needed:
            # We have enough audio, play it
            audio_chunk = bytes(speaker_buffer[:bytes_needed])
            del speaker_buffer[:bytes_needed]
        else:
            # Not enough audio ready, play silence
            output_buffer.fill(0)
            return

    # Convert audio from int16 to float32 format (required by speaker)
    audio_as_int16 = np.frombuffer(audio_chunk, dtype=np.int16)
    output_buffer[:, 0] = audio_as_int16.astype(np.float32) / 32767.0


def start_speaker():
    """Start the speaker for audio playback"""
    global speaker_stream
    speaker_stream = sd.OutputStream(
        callback=on_speaker_playback,
        channels=1,
        samplerate=SAMPLE_RATE,
        dtype=np.float32,
        blocksize=CHUNK_SIZE,
        latency="high",
    )
    speaker_stream.start()
    print("🔊 Speaker started")


def stop_speaker():
    """Stop the speaker and clear any remaining audio"""
    global speaker_stream
    if speaker_stream is not None:
        speaker_stream.stop()
        speaker_stream.close()
        speaker_stream = None
    with speaker_buffer_lock:
        speaker_buffer.clear()
    print("🔊 Speaker stopped")


# ============ Send Audio to API ============

async def send_microphone_audio_to_api(websocket):
    """Continuously send microphone audio to the API"""
    global ai_speaking_state
    
    while True:
        # Check every 50 milliseconds
        await asyncio.sleep(0.05)
        
        # Wait for speaker buffer to drain after AI finishes talking
        if ai_speaking_state == "draining":
            with speaker_buffer_lock:
                remaining_audio = len(speaker_buffer)
            
            # Check if buffer is nearly empty
            if remaining_audio < CHUNK_SIZE * 2:
                # Wait 1 second to avoid echo from room and speakers
                await asyncio.sleep(1.0)
                
                # Clear any leftover microphone audio from during playback
                while not microphone_queue.empty():
                    try:
                        microphone_queue.get_nowait()
                    except queue.Empty:
                        break
                
                ai_speaking_state = False
                print("\n🎤 Listening...")
            continue
        
        # Don't send microphone audio while AI is speaking (prevents echo)
        if ai_speaking_state:
            # Discard microphone audio to avoid sending stale audio later
            while not microphone_queue.empty():
                try:
                    microphone_queue.get_nowait()
                except queue.Empty:
                    break
            continue
        
        # Collect all available microphone audio chunks
        audio_chunks = []
        while not microphone_queue.empty():
            try:
                audio_chunks.append(microphone_queue.get_nowait())
            except queue.Empty:
                break

        # Skip if no audio to send
        if not audio_chunks:
            continue

        # Combine chunks and encode to base64
        combined_audio = b"".join(audio_chunks)
        audio_base64 = base64.b64encode(combined_audio).decode("utf-8")

        # Send to API
        await websocket.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": audio_base64,
        }))


# ============ Receive Events from API ============

async def receive_events_from_api(websocket):
    """Handle incoming messages from the API"""
    global ai_speaking_state
    
    async for message in websocket:
        # Parse JSON message
        try:
            event = json.loads(message)
        except json.JSONDecodeError:
            print("Failed to parse message")
            continue

        event_type = event.get("type", "")

        # Handle different event types
        if event_type == "session.created":
            print("✅ Session created")

        elif event_type == "session.updated":
            print("✅ Session updated")

        elif event_type == "response.audio.delta":
            # AI is sending audio chunks
            ai_speaking_state = True
            audio_base64 = event.get("delta", "")
            if audio_base64:
                audio_bytes = base64.b64decode(audio_base64)
                add_audio_to_speaker_buffer(audio_bytes)

        elif event_type == "response.audio.done":
            # AI finished sending audio, now draining buffer
            ai_speaking_state = "draining"
            print("🔊 Audio received, playing...")

        elif event_type == "response.done":
            # Complete response finished
            print("🔊 Response complete")

        elif event_type == "conversation.item.input_audio_transcription.completed":
            # Your speech was transcribed
            transcript = event.get("transcript", "")
            if transcript:
                print(f"👤 You: {transcript}")

        elif event_type == "response.audio_transcript.delta":
            # AI response transcript (streaming)
            transcript_chunk = event.get("delta", "")
            if transcript_chunk:
                print(f"🤖 {transcript_chunk}", end="", flush=True)

        elif event_type == "response.audio_transcript.done":
            # Transcript complete, add newline
            print()

        elif event_type == "error":
            error_message = event.get("error", {}).get("message")
            print(f"❌ Error: {error_message}")


# ============ Main Program ============

async def main():
    """Main program entry point"""
    if not OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY not set in .env file")
        return

    print("🚀 Simple Realtime Voice Assistant")
    print("Speak into your microphone. Press Ctrl+C to quit.\n")

    # Prepare connection headers
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "OpenAI-Beta": "realtime=v1",
    }

    # Connect to OpenAI Realtime API
    async with websockets.connect(REALTIME_URL, additional_headers=headers) as websocket:
        print("🔗 Connected to OpenAI Realtime API")

        # Configure the session
        await websocket.send(json.dumps({
            "type": "session.update",
            "session": {
                "modalities": ["audio", "text"],
                "voice": "ash",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "instructions": "You are a friendly, concise voice assistant.",
                "input_audio_transcription": {
                    "model": "gpt-4o-mini-transcribe"
                },
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.7,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 800,
                },
            },
        }))

        # Start microphone and speaker
        start_microphone()
        start_speaker()

        try:
            # Run both tasks concurrently
            await asyncio.gather(
                send_microphone_audio_to_api(websocket),
                receive_events_from_api(websocket),
            )
        finally:
            # Cleanup when done
            stop_microphone()
            stop_speaker()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye")
        stop_microphone()
        stop_speaker()