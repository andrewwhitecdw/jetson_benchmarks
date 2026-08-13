import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.download_models import unzip_model_files


class TestUnzipCleanup(unittest.TestCase):
    def test_cleanup_uses_os_remove(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, 'model.zip')
            open(zip_path, 'wb').close()
            with mock.patch('utils.download_models.subprocess.call') as mock_call, \
                 mock.patch('utils.download_models.os.remove') as mock_remove:
                mock_call.return_value = 0
                unzip_model_files('model', tmpdir)
                mock_remove.assert_called_once_with(zip_path)
                self.assertEqual(mock_call.call_count, 1)

if __name__ == '__main__':
    unittest.main()
