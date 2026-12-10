"""
Eduvance AI - Video Assembly & FFmpeg Orchestration Engine
WBS 4.3 - Video Compilation & Multimedia Packaging

Coordinates slide frames, audio narration, and subtitle tracks. If FFmpeg CLI
is detected on the system, encodes a unified 1080p MP4. If FFmpeg is absent,
packages the slide deck and audio tracks into a synchronized manifest bundle.

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Tuple, Union
from uuid import UUID

from .schemas import RenderedSlide, VideoPackageResult

_SENTINEL = object()


class VideoAssembler:
    """
    Assembles rasterized slides and audio tracks into an MP4 video or presentation bundle.
    """

    COMMON_FFMPEG_PATHS = [
        r"C:\Program Files (x86)\Labcenter Electronics\Proteus 8 Demonstration\BIN\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]

    def __init__(self, ffmpeg_binary: Optional[str] = _SENTINEL):
        if ffmpeg_binary is None:
            self.ffmpeg_path = None
        elif ffmpeg_binary is not _SENTINEL:
            self.ffmpeg_path = ffmpeg_binary
        else:
            self.ffmpeg_path = self._discover_ffmpeg()

    def _discover_ffmpeg(self) -> Optional[str]:
        # 1. System PATH
        which_path = shutil.which("ffmpeg")
        if which_path:
            return which_path

        # 2. Environment override
        env_path = os.environ.get("FFMPEG_BINARY")
        if env_path and Path(env_path).exists():
            return env_path

        # 3. Known common binary locations
        for candidate in self.COMMON_FFMPEG_PATHS:
            if Path(candidate).exists():
                return candidate

        return None

    @property
    def has_ffmpeg(self) -> bool:
        """Returns True if a working FFmpeg binary is available on the system PATH."""
        return self.ffmpeg_path is not None

    def assemble_video_package(
        self,
        lesson_id: UUID,
        slides: List[RenderedSlide],
        audio_timings: List[Tuple[int, str, float]],
        srt_path: Union[str, Path],
        output_dir: Union[str, Path],
    ) -> VideoPackageResult:
        """
        Assembles all generated components into the final video asset.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        srt_path = Path(srt_path)
        total_duration = int(round(sum(t[2] for t in audio_timings)))

        # Slide deck metadata for DB JSON storage
        slide_deck_json = [
            {
                "slide_number": s.slide_number,
                "image_path": str(s.image_path),
                "width": s.width,
                "height": s.height,
            }
            for s in slides
        ]

        video_target_path = output_dir / f"lesson_{lesson_id}.mp4"

        is_compiled = False
        final_video_path: Optional[str] = None

        # 1. If FFmpeg is installed, attempt encoding MP4 with narration audio and slides
        if self.has_ffmpeg:
            is_compiled = self._encode_with_ffmpeg(slides, audio_timings, srt_path, video_target_path)
            if is_compiled:
                final_video_path = str(video_target_path)

        master_audio_target = output_dir / "master_narration.mp3"
        if master_audio_target.exists():
            master_audio_path = str(master_audio_target)
        elif audio_timings:
            master_audio_path = str(audio_timings[0][1])
        else:
            master_audio_path = None

        # 2. Build multimedia manifest bundle
        manifest_path = output_dir / "lesson_video_manifest.json"
        manifest_data = {
            "lesson_id": str(lesson_id),
            "duration_seconds": total_duration,
            "is_compiled_mp4": is_compiled,
            "video_path": final_video_path,
            "srt_path": str(srt_path),
            "slides": slide_deck_json,
            "audio_tracks": [
                {"slide_number": t[0], "audio_path": str(t[1]), "duration_seconds": t[2]}
                for t in audio_timings
            ],
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        return VideoPackageResult(
            lesson_id=lesson_id,
            slide_deck_json=slide_deck_json,
            script_json=manifest_data,
            audio_path=master_audio_path,
            srt_subtitles_path=str(srt_path),
            video_path=final_video_path,
            duration_seconds=total_duration,
            is_compiled_mp4=is_compiled,
        )

    def _encode_with_ffmpeg(
        self,
        slides: List[RenderedSlide],
        audio_timings: List[Tuple[int, str, float]],
        srt_path: Path,
        output_mp4: Path,
    ) -> bool:
        """Invokes FFmpeg to compile slides and narration audio into an MP4 container."""
        if not self.ffmpeg_path:
            return False

        temp_dir = output_mp4.parent / ".ffmpeg_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        concat_file = temp_dir / "slides_concat.txt"
        audio_concat_file = temp_dir / "audio_concat.txt"

        try:
            # 1. Build concat demuxer file for slides
            with open(concat_file, "w", encoding="utf-8") as f:
                for s, (_, _, dur) in zip(slides, audio_timings):
                    escaped_img = str(Path(s.image_path).resolve()).replace("\\", "/")
                    f.write(f"file '{escaped_img}'\n")
                    f.write(f"duration {dur}\n")
                if slides:
                    escaped_last = str(Path(slides[-1].image_path).resolve()).replace("\\", "/")
                    f.write(f"file '{escaped_last}'\n")

            # 2. Build concat demuxer file for audio tracks
            has_audio = False
            if audio_timings:
                valid_audio_files = []
                for _, aud_path, _ in audio_timings:
                    p = Path(aud_path)
                    if p.exists() and p.stat().st_size > 0:
                        valid_audio_files.append(p)
                if valid_audio_files:
                    with open(audio_concat_file, "w", encoding="utf-8") as f:
                        for p in valid_audio_files:
                            escaped_aud = str(p.resolve()).replace("\\", "/")
                            f.write(f"file '{escaped_aud}'\n")
                    has_audio = True

            total_duration = sum(t[2] for t in audio_timings) if audio_timings else 0.0

            # 3. Construct FFmpeg command including video, audio, and subtitle streams
            cmd = [
                self.ffmpeg_path,
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_file),
            ]

            if has_audio:
                cmd.extend(["-f", "concat", "-safe", "0", "-i", str(audio_concat_file)])

            has_subtitles = srt_path.exists() and srt_path.stat().st_size > 0
            if has_subtitles:
                cmd.extend(["-i", str(srt_path)])

            cmd.extend([
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-r", "30",
            ])

            if has_audio:
                cmd.extend([
                    "-c:a", "aac",
                    "-b:a", "192k",
                ])

            if has_subtitles:
                cmd.extend([
                    "-c:s", "mov_text",
                ])

            if total_duration > 0:
                cmd.extend(["-t", f"{total_duration:.2f}"])

            cmd.append(str(output_mp4))

            process = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
            )

            # If failed with subtitles embedded, retry without subtitle stream
            if process.returncode != 0 and has_subtitles:
                fallback_cmd = [
                    self.ffmpeg_path,
                    "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", str(concat_file),
                ]
                if has_audio:
                    fallback_cmd.extend(["-f", "concat", "-safe", "0", "-i", str(audio_concat_file)])
                fallback_cmd.extend([
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-r", "30",
                ])
                if has_audio:
                    fallback_cmd.extend(["-c:a", "aac", "-b:a", "192k"])
                if total_duration > 0:
                    fallback_cmd.extend(["-t", f"{total_duration:.2f}"])
                fallback_cmd.append(str(output_mp4))

                process = subprocess.run(
                    fallback_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=120,
                )

            # Extract unified master narration mp3 from output_mp4 if successfully compiled
            if process.returncode == 0 and output_mp4.exists() and has_audio:
                master_audio_target = output_mp4.parent / "master_narration.mp3"
                try:
                    subprocess.run(
                        [
                            self.ffmpeg_path, "-y",
                            "-i", str(output_mp4),
                            "-vn",
                            "-c:a", "libmp3lame",
                            str(master_audio_target),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=30,
                    )
                except Exception:
                    pass

            # Cleanup temp demuxer files
            if concat_file.exists():
                concat_file.unlink()
            if audio_concat_file.exists():
                audio_concat_file.unlink()
            if temp_dir.exists():
                try:
                    temp_dir.rmdir()
                except OSError:
                    pass

            return process.returncode == 0 and output_mp4.exists()
        except Exception:
            return False
