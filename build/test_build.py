"""Exercise the build CLI against offline fixtures and the real DeepL SDK."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import deepl


BUILD_DIR = Path(__file__).resolve().parent


class BuildPipelineTest(unittest.TestCase):
    def run_build(self, episode_ids, *, fail_ids=(), missing_audio_ids=()):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_dir = root / "build"
            build_dir.mkdir()
            for script in ("build.py", "translate.py"):
                shutil.copy(BUILD_DIR / script, build_dir / script)

            spec = importlib.util.spec_from_file_location("translate", build_dir / "translate.py")
            translator = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(translator)

            def detail(episode_id):
                if episode_id in fail_ids:
                    raise RuntimeError("fixture episode detail failed")
                return {
                    "title": f"Episode {episode_id}",
                    "date": "2026-12-04T08:00:00Z",
                    "audioUrl": "" if episode_id in missing_audio_ids else "https://example.invalid/audio",
                    "duration": 10,
                    "imageUrl": "",
                    "paragraphs": [],
                }

            fetch = SimpleNamespace(
                fetch_episode_list=lambda: [{"id": i, "title": f"Episode {i}"} for i in episode_ids],
                fetch_episode_detail=detail,
                download_mp3=lambda url, path: Path(path).write_bytes(b"offline fixture"),
            )
            align = SimpleNamespace(
                run_whisper=Mock(return_value=[]),
                align_words=lambda *_: [
                    {"text": "Hallo", "isHeadline": True, "words": [{"word": "Hallo"}]},
                ],
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch.dict(sys.modules, {"fetch_episodes": fetch, "align": align, "translate": translator}),
                patch.dict("os.environ", {"DEEPL_API_KEY": "offline-fixture-key"}),
                patch.object(sys, "argv", [str(build_dir / "build.py"), "--model", "base", "--limit", "5"]),
                patch.object(deepl.DeepLClient, "translate_text", autospec=True,
                             return_value=[SimpleNamespace(text="Hello")]) as translate,
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                exit_code = 0
                try:
                    runpy.run_path(str(build_dir / "build.py"), run_name="__main__")
                except SystemExit as exc:
                    exit_code = exc.code

            def read_json(path):
                full = root / path
                return json.loads(full.read_text()) if full.exists() else None

            return SimpleNamespace(
                code=exit_code,
                stdout=stdout.getvalue(),
                stderr=stderr.getvalue(),
                manifest=read_json("new_episodes.json"),
                index=read_json("site/data/episodes.json"),
                episode=read_json("site/data/1.json"),
                translate=translate,
            )

    def test_success_translates_with_sdk_2_client(self):
        result = self.run_build([1])
        self.assertEqual(result.code, 0)
        self.assertEqual(result.episode["paragraphs"][0]["words"][0]["translation"], "Hello")
        self.assertEqual([item["id"] for item in result.index], [1])
        client, words = result.translate.call_args.args
        self.assertIsInstance(client, deepl.DeepLClient)
        self.assertEqual(words, ["Hallo"])
        self.assertEqual(result.translate.call_args.kwargs, {"source_lang": "DE", "target_lang": "EN-US"})

    def test_all_failed_exits_nonzero_without_writing_publish_outputs(self):
        result = self.run_build([1, 2], fail_ids={1}, missing_audio_ids={2})
        self.assertEqual(result.code, 1)
        self.assertIn("all 2 attempted episodes failed to build", result.stderr)
        self.assertIsNone(result.manifest)
        self.assertIsNone(result.index)

    def test_empty_feed_is_successful(self):
        result = self.run_build([])
        self.assertEqual(result.code, 0)
        self.assertEqual(result.manifest, [])
        result.translate.assert_not_called()

    def test_partial_success_keeps_the_successful_episode(self):
        result = self.run_build([1, 2], fail_ids={2})
        self.assertEqual(result.code, 0)
        self.assertIn("Error processing 2", result.stdout)
        self.assertEqual([item["id"] for item in result.manifest], [1])


if __name__ == "__main__":
    unittest.main()
