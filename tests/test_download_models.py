import sys
import unittest
from unittest.mock import patch

import pandas as pd

from utils import download_models


class TestDownloadArgparser(unittest.TestCase):
    def test_default_arguments(self):
        with patch.object(sys, 'argv', ['download_models.py']):
            args = download_models.download_argparser()
        self.assertEqual(args.csv_file_path, './orin-benchmarks.csv')
        self.assertIsNone(args.save_dir)
        self.assertFalse(args.all)
        self.assertIsNone(args.model_name)

    def test_model_name_argument(self):
        with patch.object(sys, 'argv', ['download_models.py', '--model_name', 'resnet']):
            args = download_models.download_argparser()
        self.assertEqual(args.model_name, 'resnet')
        self.assertFalse(args.all)

    def test_all_argument(self):
        with patch.object(sys, 'argv', ['download_models.py', '--all']):
            args = download_models.download_argparser()
        self.assertTrue(args.all)
        self.assertIsNone(args.model_name)

    def test_csv_file_path_argument(self):
        with patch.object(sys, 'argv', ['download_models.py', '--csv_file_path', '/custom/path.csv']):
            args = download_models.download_argparser()
        self.assertEqual(args.csv_file_path, '/custom/path.csv')

    def test_mutual_exclusion_all_and_model_name(self):
        with patch.object(sys, 'argv', ['download_models.py', '--all', '--model_name', 'resnet']):
            with self.assertRaises(SystemExit):
                download_models.download_argparser()


class TestMain(unittest.TestCase):
    @staticmethod
    def _csv_df(rows):
        return pd.DataFrame(rows, columns=['URL', 'FrameWork', 'ModelName'])

    @patch('utils.download_models.unzip_model_files')
    @patch('utils.download_models.download_models')
    @patch('utils.download_models.pd.read_csv')
    def test_all_downloads_onnx_and_unzips(self, mock_read_csv, mock_download, mock_unzip):
        mock_read_csv.return_value = self._csv_df([
            ['http://example.com/m.zip', 'onnx', 'm'],
        ])
        with patch.object(sys, 'argv', ['download_models.py', '--all', '--save_dir', '/tmp']):
            download_models.main()
        mock_download.assert_called_once_with('http://example.com/m.zip', '/tmp')
        mock_unzip.assert_called_once_with(model_name='m', save_dir='/tmp')

    @patch('utils.download_models.unzip_model_files')
    @patch('utils.download_models.download_models')
    @patch('utils.download_models.pd.read_csv')
    def test_all_mixed_frameworks_downloads_all_unzips_only_onnx(self, mock_read_csv, mock_download, mock_unzip):
        mock_read_csv.return_value = self._csv_df([
            ['http://example.com/a.zip', 'onnx', 'a'],
            ['http://example.com/b.zip', 'pytorch', 'b'],
        ])
        with patch.object(sys, 'argv', ['download_models.py', '--all', '--save_dir', '/tmp']):
            download_models.main()
        self.assertEqual(mock_download.call_count, 2)
        mock_unzip.assert_called_once_with(model_name='a', save_dir='/tmp')

    @patch('utils.download_models.download_models')
    @patch('utils.download_models.pd.read_csv')
    def test_supported_model_name_resnet_downloads(self, mock_read_csv, mock_download):
        mock_read_csv.return_value = self._csv_df([
            ['http://example.com/inception.zip', 'onnx', 'inception_v4'],
            ['http://example.com/vgg19.zip', 'onnx', 'vgg19'],
            ['http://example.com/super_resolution.zip', 'onnx', 'super_resolution'],
            ['http://example.com/unet.zip', 'onnx', 'unet'],
            ['http://example.com/pose.zip', 'onnx', 'pose_estimation'],
            ['http://example.com/tiny-yolov3.zip', 'onnx', 'tiny-yolov3'],
            ['http://example.com/resnet.zip', 'onnx', 'resnet'],
        ])
        with patch.object(sys, 'argv', ['download_models.py', '--model_name', 'resnet', '--save_dir', '/tmp']):
            download_models.main()
        mock_download.assert_called_once_with('http://example.com/resnet.zip', '/tmp')

    @patch('utils.download_models.unzip_model_files')
    @patch('utils.download_models.download_models')
    @patch('utils.download_models.pd.read_csv')
    def test_supported_model_name_super_resolution_downloads_and_unzips(self, mock_read_csv, mock_download, mock_unzip):
        mock_read_csv.return_value = self._csv_df([
            ['http://example.com/inception.zip', 'onnx', 'inception_v4'],
            ['http://example.com/vgg19.zip', 'onnx', 'vgg19'],
            ['http://example.com/super_resolution.zip', 'onnx', 'super_resolution'],
        ])
        with patch.object(sys, 'argv', ['download_models.py', '--model_name', 'super_resolution', '--save_dir', '/tmp']):
            download_models.main()
        mock_download.assert_called_once_with('http://example.com/super_resolution.zip', '/tmp')
        mock_unzip.assert_called_once_with(model_name='super_resolution', save_dir='/tmp')

    @patch('utils.download_models.pd.read_csv')
    def test_unsupported_model_name_does_nothing(self, mock_read_csv):
        with patch.object(sys, 'argv', ['download_models.py', '--model_name', 'unknown', '--save_dir', '/tmp']):
            download_models.main()
        mock_read_csv.assert_not_called()


class TestDownloadCommand(unittest.TestCase):
    @patch('utils.download_models.subprocess.call')
    def test_wget_command_arguments(self, mock_call):
        download_models.download_models('http://example.com/m.zip', '/tmp')
        args = mock_call.call_args[0][0]
        self.assertEqual(args[0], 'wget')
        self.assertIn('http://example.com/m.zip', args)
        self.assertIn('-P/tmp', args)


if __name__ == '__main__':
    unittest.main()
