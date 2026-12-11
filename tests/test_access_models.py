"""Check first-use download verification and reuse without network access."""

import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import access_models


class ModelCacheTests(unittest.TestCase):
    def test_invalid_download_is_discarded_then_verified_checkpoint_is_cached(self):
        payload = b'ACCESS checkpoint fixture'
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict('os.environ', {'XDG_CACHE_HOME': directory}), \
                 patch.object(access_models, 'CHECKPOINT_SHA256', expected), \
                 patch.object(access_models, 'urlopen', side_effect=[io.BytesIO(b'bad'), io.BytesIO(payload)]) as fetch:
                path = Path(directory) / 'access-ec' / '2.3.0' / 'best_model.pt'
                with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                    access_models.checkpoint_path()
                self.assertFalse(path.exists())
                self.assertEqual(access_models.checkpoint_path(), path)
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(access_models.checkpoint_path(), path)
                self.assertEqual(fetch.call_count, 2)


if __name__ == '__main__':
    unittest.main()
