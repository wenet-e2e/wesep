import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


class OnlineShardTest(unittest.TestCase):

    def test_worker_failure_preserves_published_shards(self):
        script = (Path(__file__).resolve().parents[1] / 'tools' /
                  'make_shards_from_samples_online.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / 'samples.jsonl'
            shards = root / 'shards'
            manifest = root / 'shard.list'
            paths = [root / 'one.wav', root / 'two.wav']
            rows = [
                dict(key=p.stem, spk=['A'], src={'A': [str(p)]}) for p in paths
            ]
            samples.write_text(''.join(json.dumps(s) + '\n' for s in rows),
                               encoding='utf8')
            cmd = [
                sys.executable,
                str(script), '--samples',
                str(samples), '--num_threads', '2', '--num_utts_per_shard',
                '1',
                str(shards),
                str(manifest)
            ]
            for path in paths:
                path.write_bytes(path.stem.encode())
            subprocess.run(cmd, check=True, timeout=30)
            before = manifest.read_bytes()
            archives = [Path(s) for s in before.decode().splitlines()]
            self.assertEqual(len(archives), 2)
            for archive, path in zip(archives, paths):
                with tarfile.open(archive) as tar:
                    self.assertEqual(
                        tar.extractfile(path.name).read(), path.read_bytes())
            contents = [p.read_bytes() for p in archives]

            paths[0].write_bytes(b'changed')
            paths[1].unlink()
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'two.wav', result.stderr)
            self.assertEqual(manifest.read_bytes(), before)
            self.assertEqual([p.read_bytes() for p in archives], contents)
            self.assertEqual(set(shards.iterdir()), set(archives))


if __name__ == '__main__':
    unittest.main()
