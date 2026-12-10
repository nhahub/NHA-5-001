"""
Eduvance AI - Neural Audio Narration Synthesizer
WBS 4.3 - edge-tts Narration Engine

Synthesizes high-fidelity natural speech for lesson slides using Microsoft edge-tts,
with an offline deterministic fallback ensuring zero external failure risk during tests.

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

import asyncio
from pathlib import Path
import struct
from typing import List, Optional, Tuple, Union

try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

from .schemas import SlideSpec


class AudioSynthesizer:
    """
    Synthesizes narration voiceovers for lesson slides with edge-tts and offline fallback.
    """

    DEFAULT_VOICE = "en-US-ChristopherNeural"
    ALT_VOICE = "en-US-JennyNeural"

    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        words_per_minute: int = 140,
        prefer_offline_mock: bool = False,
    ):
        self.voice = voice
        self.wpm = words_per_minute
        self.prefer_offline_mock = prefer_offline_mock

    async def synthesize_slide_audio(
        self,
        text: str,
        output_path: Union[str, Path],
        voice: Optional[str] = None,
    ) -> float:
        """
        Synthesizes audio for a single slide's narration script.

        Returns:
            Duration in seconds.

        Raises:
            RuntimeError: If live synthesis fails and prefer_offline_mock is False.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        chosen_voice = voice or self.voice

        # Calculate estimated duration based on speech cadence
        word_count = max(1, len(text.split()))
        estimated_duration = round((word_count / self.wpm) * 60.0, 2)

        # 1. Deterministic offline mock is restricted strictly to tests
        if self.prefer_offline_mock:
            self._write_offline_audio_stub(output_path, estimated_duration)
            return estimated_duration

        # 2. Real production TTS synthesis via edge-tts
        if not HAS_EDGE_TTS:
            raise RuntimeError(
                "edge-tts library is not installed. Live audio synthesis requires edge-tts."
            )

        try:
            communicate = edge_tts.Communicate(text, chosen_voice)
            await communicate.save(str(output_path))
            if not output_path.exists() or output_path.stat().st_size == 0:
                raise RuntimeError(
                    f"edge-tts failed to produce an audio file at '{output_path}'."
                )
            return estimated_duration
        except Exception as exc:
            if output_path.exists() and output_path.stat().st_size == 0:
                output_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"TTS audio synthesis failed for voice '{chosen_voice}': {exc}"
            ) from exc

    async def synthesize_deck_audio(
        self,
        slides: List[SlideSpec],
        output_dir: Union[str, Path],
        voice: Optional[str] = None,
    ) -> List[Tuple[int, str, float]]:
        """
        Synthesizes audio for all slides in a deck.

        Returns:
            List of tuples (slide_number, audio_file_path, duration_seconds).
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results: List[Tuple[int, str, float]] = []
        for slide in slides:
            file_name = f"audio_{slide.slide_number:02d}.mp3"
            target_path = output_dir / file_name
            duration = await self.synthesize_slide_audio(slide.narration_script, target_path, voice)
            results.append((slide.slide_number, str(target_path), duration))

        return results

    def _write_offline_audio_stub(self, path: Path, duration_seconds: float):
        """
        Writes a valid, portable audio file stub containing silent MP3 frames
        or RIFF WAV data for deterministic offline test execution.
        """
        # Create a lightweight standard RIFF WAV header for pure determinism
        sample_rate = 16000
        num_channels = 1
        bytes_per_sample = 2
        total_samples = int(sample_rate * min(duration_seconds, 1.0))
        data_size = total_samples * num_channels * bytes_per_sample

        # RIFF header
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            num_channels,
            sample_rate,
            sample_rate * num_channels * bytes_per_sample,
            num_channels * bytes_per_sample,
            16,  # bits per sample
            b"data",
            data_size,
        )

        with open(path, "wb") as f:
            f.write(header)
            f.write(b"\x00" * data_size)
