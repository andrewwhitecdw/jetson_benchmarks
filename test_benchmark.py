import pytest
from unittest.mock import patch, MagicMock

import benchmark


def _make_args(model_name='inception_v4', run_all=False):
    args = MagicMock()
    args.all = run_all
    args.model_name = model_name
    args.csv_file_path = 'benchmark_csv/backup.csv'
    args.model_dir = '/tmp/models'
    args.precision = 'fp16'
    args.jetson_devkit = 'orin'
    args.gpu_freq = 0
    args.dla_freq = 0
    args.power_mode = 'MAXN'
    args.jetson_clocks = False
    args.plot = False
    return args


def test_unsupported_model_name_raises():
    args = _make_args(model_name='not_a_model')
    mock_model = MagicMock()
    mock_model.execute.return_value = False
    mock_model.report.return_value = (None, None)

    with patch('benchmark.benchmark_argparser') as mock_parser_cls, \
         patch('benchmark.utilities') as mock_utilities_cls, \
         patch('benchmark.read_write_data') as mock_read_write_data_cls, \
         patch('benchmark.run_benchmark_models') as mock_run_benchmark_models_cls, \
         patch('benchmark.pd.DataFrame'):

        mock_parser_cls.return_value.make_args.return_value = args
        mock_utilities_cls.return_value.check_trt.return_value = False
        mock_read_write_data_cls.return_value = MagicMock()
        mock_run_benchmark_models_cls.return_value = mock_model

        with pytest.raises(ValueError, match='Unsupported model_name: not_a_model'):
            benchmark.main()

        mock_run_benchmark_models_cls.assert_not_called()


def test_supported_model_dispatches_to_correct_index():
    args = _make_args(model_name='vgg19')
    mock_model = MagicMock()
    mock_model.execute.return_value = False
    mock_model.report.return_value = (None, None)

    with patch('benchmark.benchmark_argparser') as mock_parser_cls, \
         patch('benchmark.utilities') as mock_utilities_cls, \
         patch('benchmark.read_write_data') as mock_read_write_data_cls, \
         patch('benchmark.run_benchmark_models') as mock_run_benchmark_models_cls, \
         patch('benchmark.pd.DataFrame'):

        mock_parser_cls.return_value.make_args.return_value = args
        mock_utilities_cls.return_value.check_trt.return_value = False
        mock_read_write_data_cls.return_value = MagicMock()
        mock_run_benchmark_models_cls.return_value = mock_model

        benchmark.main()

        mock_run_benchmark_models_cls.assert_called_once_with(
            csv_file_path=args.csv_file_path,
            model_path=args.model_dir,
            precision=args.precision,
            benchmark_data=mock_read_write_data_cls.return_value,
        )
