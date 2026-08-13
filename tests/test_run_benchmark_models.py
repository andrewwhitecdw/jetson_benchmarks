import unittest
from unittest.mock import patch, MagicMock

from utils.run_benchmark_models import run_benchmark_models


class TestRunBenchmarkModels(unittest.TestCase):
    def setUp(self):
        self.benchmark_data = MagicMock()
        self.benchmark_data.benchmark_csv.return_value = (
            'resnet', 'onnx', 1, 1024, 512, 'input', 'output', 1, 2
        )
        self.benchmark_data.framework2ext.return_value = 'onnx'
        self.runner = run_benchmark_models(
            'bench.csv', '/models', 'int8', self.benchmark_data
        )

    @patch('utils.run_benchmark_models.load_store_engine')
    def test_execute_stops_on_download_error(self, mock_engine_cls):
        mock_engine = MagicMock()
        mock_engine.check_downloaded_models.return_value = True
        mock_engine_cls.return_value = mock_engine

        result = self.runner.execute(0)

        self.assertTrue(result)
        mock_engine.engine_gen.assert_not_called()
        mock_engine.save_all.assert_not_called()
        mock_engine.load_all.assert_not_called()

    @patch('utils.run_benchmark_models.load_store_engine')
    def test_execute_runs_full_pipeline(self, mock_engine_cls):
        mock_engine = MagicMock()
        mock_engine.check_downloaded_models.return_value = False
        mock_engine.engine_gen.return_value = (['cmd1'], ['model1'])
        mock_engine_cls.return_value = mock_engine

        result = self.runner.execute(0)

        self.assertFalse(result)
        mock_engine.engine_gen.assert_called_once()
        mock_engine.save_all.assert_called_once()
        mock_engine.load_all.assert_called_once()
        self.assertEqual(self.runner.models, ['model1'])

    def test_report_appends_model_name(self):
        self.runner.model_name = 'resnet'
        self.runner.batch_size_gpu = 1
        self.runner.batch_size_dla = 2
        self.runner.models = ['model1']
        self.benchmark_data.calculate_fps.return_value = (
            [0, 0, 0, 30.5, 0, 'old_name'], 0
        )

        latency_fps, error_log = self.runner.report()

        self.assertEqual(latency_fps[-1], 'resnet')

    def test_remove_calls_remove_all(self):
        self.runner.trt_engine = MagicMock()
        self.runner.models = ['model1']

        self.runner.remove()

        self.runner.trt_engine.remove_all.assert_called_once_with(
            models=['model1']
        )
