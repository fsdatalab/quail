"""Small WAV audio clips written in a test."""

import io
import math
import struct
import wave


def wav(seconds: float = 1.0, frequency: float = 440.0,
        sample_rate: int = 16_000, channels: int = 1) -> bytes:
    """Return a PCM-16 WAV sine wave of the given duration and pitch."""
    num_frames = int(round(seconds * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        samples = [
            int(round(16000.0 * math.sin(
                2.0 * math.pi * frequency * index / sample_rate)))
            for index in range(num_frames)
        ]
        if channels == 1:
            writer.writeframes(struct.pack(f"<{num_frames}h", *samples))
        else:
            interleaved = [value for value in samples for _ in range(channels)]
            writer.writeframes(struct.pack(f"<{len(interleaved)}h", *interleaved))
    return buf.getvalue()
