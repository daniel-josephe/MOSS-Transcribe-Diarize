from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moss_transcribe_diarize.app.jobs import JobManager, JobRecord
from moss_transcribe_diarize.app.model_runner import TranscriptionResult
from moss_transcribe_diarize.transcript_parser import parse_transcript


class FakeRunner:
    model_path = "fake-model"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path, **kwargs):
        self.calls.append(Path(audio_path))
        index = len(self.calls)
        return TranscriptionResult(
            text=f"[0][S01]chunk {index}[1.5]",
            prompt_len=10,
            generated_tokens=5,
            elapsed_sec=0.1,
            model=self.model_path,
            audio=str(audio_path),
            decoding="greedy",
            temperature=None,
        )


class BatchTranscriptionTest(unittest.TestCase):
    def test_long_media_is_split_and_timestamps_are_shifted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            job_dir = root / "job"
            job_dir.mkdir()
            source = job_dir / "input.mp4"
            source.write_bytes(b"media")
            runner = FakeRunner()
            manager = JobManager(
                root / "runs",
                runner,
                prompt="prompt",
                max_length=131072,
                max_new_tokens=2048,
            )
            manager.model_runner = runner
            job = JobRecord(
                id="job",
                status="queued",
                media_name="input.mp4",
                input_path=str(source),
                job_dir=str(job_dir),
                inference_prompt="prompt",
                max_length=131072,
                max_new_tokens=2048,
                decoding="greedy",
                temperature=None,
            )

            def fake_ffmpeg_run(command, **kwargs):
                output_pattern = Path(command[-1])
                output_pattern.parent.mkdir(parents=True, exist_ok=True)
                for index in range(2):
                    output_pattern.parent.joinpath(f"chunk_{index:04d}.wav").write_bytes(b"wav")
                return SimpleNamespace(returncode=0)

            availability = SimpleNamespace(available=True, ffmpeg="ffmpeg", ffprobe="ffprobe")
            with (
                patch("moss_transcribe_diarize.app.jobs.detect_ffmpeg", return_value=availability),
                patch(
                    "moss_transcribe_diarize.app.jobs.probe_media",
                    return_value={
                        "format": {"duration": "601"},
                        "streams": [{"codec_type": "audio"}],
                    },
                ),
                patch("moss_transcribe_diarize.app.jobs.subprocess.run", side_effect=fake_ffmpeg_run),
            ):
                result = manager._transcribe_job_media(job, lambda *args: None)

            segments = parse_transcript(result.text)
            self.assertEqual(len(runner.calls), 2)
            self.assertEqual([segment.start for segment in segments], [0.0, 300.0])
            self.assertEqual([segment.end for segment in segments], [1.5, 301.5])
            self.assertEqual([segment.speaker for segment in segments], ["S01", "S02"])
            self.assertEqual(result.generated_tokens, 10)
