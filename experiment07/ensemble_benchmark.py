#!/usr/bin/env python3
"""Experiment 05's benchmark generalized to a five-fold ensemble of any experiment-02 pool.

Shared helpers are imported unchanged from experiments/05_prediction_efficiency/
benchmark_inference.py. Only the pieces that hard-code fold 4, the dataset or the
trainer are redefined here, with identical predictor settings.

Modes:
  full     Exp 05 protocol: process-cold single case, warmed latency pass,
           timed batch repeats, then an untimed pass that saves probabilities.
  single   One untimed batch pass that saves probabilities.
  parity   One batch pass without probabilities (used with --folds 4).
"""

import argparse
import gc
import importlib
from importlib.metadata import version
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
b05 = importlib.import_module("experiments.05_prediction_efficiency.benchmark_inference")

TRAINER_NAME = b05.TRAINER_NAME
CHECKPOINT = b05.CHECKPOINT
PLANS = b05.PLANS
CONFIGURATION = b05.CONFIGURATION
SEED = b05.SEED
ENSEMBLE_FOLDS = (0, 1, 2, 3, 4)


def folds_tag(folds):
    return "folds" + "".join(str(fold) for fold in folds)


def build_predict_command(input_dir, prediction_dir, device, dataset_id=b05.DATASET_ID,
                          folds=ENSEMBLE_FOLDS, save_probabilities=False):
    """Exp 05's command with a fold list; identical to Exp 05 for dataset 1, fold 4."""
    command = [
        sys.executable, '-c', b05.CLI_ENTRY_POINT,
        '-i', str(input_dir), '-o', str(prediction_dir),
        '-d', str(dataset_id), '-p', PLANS, '-c', CONFIGURATION,
        '-f', *(str(fold) for fold in folds), '-tr', TRAINER_NAME, '-chk', CHECKPOINT,
        '-device', device, '-step_size', '0.5',
        '-npp', str(b05.PREPROCESSING_WORKERS), '-nps', str(b05.EXPORT_WORKERS),
        '--disable_progress_bar',
    ]
    if save_probabilities:
        command.append('--save_probabilities')
    return command


def run_cli_prediction(args, input_dir, prediction_dir, source_sizes, log_path, timing_path,
                       env, measurement, repeat=None, save_probabilities=False):
    record = b05.timed_subprocess(
        build_predict_command(input_dir, prediction_dir, args.device, args.dataset_id,
                              args.folds, save_probabilities),
        log_path, timing_path, env,
        {'measurement': measurement, 'seed': SEED, 'folds': list(args.folds),
         'pool': args.pool, 'dataset_id': args.dataset_id, 'checkpoint': CHECKPOINT,
         'device': args.device, 'repeat': repeat, 'save_probabilities': save_probabilities,
         'case_count': len(source_sizes), 'case_ids': list(source_sizes),
         'prediction_dir': str(prediction_dir)},
    )
    try:
        b05.validate_masks(prediction_dir, source_sizes)
    except Exception as error:
        record.update(status='output_validation_failed', mask_validation='failed',
                      error=f'{type(error).__name__}: {error}')
        b05.write_json(timing_path, record)
        raise
    record['mask_validation'] = 'passed'
    b05.write_json(timing_path, record)
    return record


def measure_latency(args, device, model_folder, case_lists, source_sizes):
    """Exp 05's warmed latency pass, loading all ensemble folds."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from torch._dynamo import OptimizedModule

    def sync():
        if device.type == 'mps':
            torch.mps.synchronize()

    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
        perform_everything_on_device=False, device=device,
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    sync()
    started = time.monotonic()
    predictor.initialize_from_trained_model_folder(
        str(model_folder), use_folds=tuple(args.folds), checkpoint_name=CHECKPOINT)
    sync()
    load_seconds = time.monotonic() - started
    if predictor.trainer_name != TRAINER_NAME:
        raise RuntimeError(f'Checkpoint trainer differs from {TRAINER_NAME}')
    if len(predictor.list_of_parameters) != len(args.folds):
        raise RuntimeError('Loaded fold count differs from the requested folds')
    predictor_details = {
        'network_compiled': isinstance(predictor.network, OptimizedModule),
        'allowed_mirroring_axes': predictor.allowed_mirroring_axes,
        'loaded_fold_count': len(predictor.list_of_parameters),
    }
    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=False)
    started = time.monotonic()
    preprocessed = []
    for files, case_id in zip(case_lists, source_sizes):
        data, _, _ = preprocessor.run_case(
            files, None, predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json)
        preprocessed.append((case_id, torch.from_numpy(data)))
    preprocessing_seconds = time.monotonic() - started

    started = time.monotonic()
    for _, data in preprocessed[:min(args.warmup_images, len(preprocessed))]:
        sync()
        logits = predictor.predict_logits_from_preprocessed_data(data)
        sync()
        del logits
    warmup_seconds = time.monotonic() - started

    rows = []
    seconds = []
    for repeat in range(1, args.latency_repeats + 1):
        for case_id, data in preprocessed:
            sync()
            started = time.monotonic()
            logits = predictor.predict_logits_from_preprocessed_data(data)
            sync()
            elapsed = time.monotonic() - started
            del logits
            seconds.append(elapsed)
            width, height = source_sizes[case_id]
            rows.append({
                'seed': SEED, 'folds': folds_tag(args.folds), 'pool': args.pool,
                'checkpoint': CHECKPOINT, 'device': args.device, 'repeat': repeat,
                'image_id': case_id, 'width_pixels': width, 'height_pixels': height,
                'pixel_count': width * height, 'inference_seconds': elapsed,
            })
    high_water_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        'seed': SEED, 'folds': folds_tag(args.folds), 'pool': args.pool,
        'checkpoint': CHECKPOINT, 'device': args.device,
        'latency_repeats': args.latency_repeats, 'model_load_seconds': load_seconds,
        'preprocessing_seconds': preprocessing_seconds, 'warmup_seconds': warmup_seconds,
        'parent_process_high_water_rss_mib': high_water_rss / (1024**2 if sys.platform == 'darwin' else 1024),
        **b05.spread_stats(seconds, n_images=len(source_sizes)),
    }
    del predictor, preprocessor, preprocessed
    return rows, summary, predictor_details


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nnunet-raw', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--predictions-dir', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--pool', required=True, type=int)
    parser.add_argument('--dataset-id', required=True, type=int)
    parser.add_argument('--folds', type=int, nargs='+', default=list(ENSEMBLE_FOLDS))
    parser.add_argument('--mode', choices=('full', 'single', 'parity'), required=True)
    parser.add_argument('--case-limit', type=b05.case_limit_value)
    parser.add_argument('--throughput-repeats', type=b05.positive_int, default=3)
    parser.add_argument('--latency-repeats', type=b05.positive_int, default=1)
    parser.add_argument('--warmup-images', type=b05.nonnegative_int, default=3)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not os.environ.get('nnUNet_results'):
        parser.error('nnUNet_results must be supplied by the runner')
    if os.environ.get('DATA_EFFICIENCY_EPOCHS') != '150':
        parser.error('DATA_EFFICIENCY_EPOCHS must be 150')
    args.folds = tuple(args.folds)
    args.nnunet_raw = args.nnunet_raw.resolve()
    output_dir = args.output_dir.resolve()
    predictions_dir = args.predictions_dir.resolve()
    try:
        if output_dir.is_relative_to(predictions_dir) or predictions_dir.is_relative_to(output_dir):
            raise ValueError('Report and prediction directories must be separate')
        b05.prepare_output_dir(output_dir)
        b05.prepare_output_dir(predictions_dir)
        images_dir, case_lists, source_sizes = b05.discover_cases(args.nnunet_raw, args.case_limit)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    os.environ['nnUNet_raw'] = str(args.nnunet_raw)

    import torch
    from nnunetv2.configuration import default_num_processes
    from nnunetv2.utilities.file_path_utilities import get_output_folder

    device = torch.device(args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS device requested but not available')
    torch.set_num_threads(multiprocessing.cpu_count() if device.type == 'cpu' else 1)
    if device.type == 'mps':
        torch.set_num_interop_threads(1)
    model_folder = Path(get_output_folder(args.dataset_id, TRAINER_NAME, PLANS, CONFIGURATION))
    checkpoints = {fold: model_folder / f'fold_{fold}' / CHECKPOINT for fold in args.folds}
    tag = f'{args.device}_{folds_tag(args.folds)}'
    settings_path = output_dir / f'inference_settings_{tag}.json'
    env = os.environ.copy()
    settings = {
        'status': 'running', 'mode': args.mode, 'python_version': platform.python_version(),
        'python_executable': sys.executable, 'torch_version': torch.__version__,
        'nnunet_version': version('nnunetv2'), 'psutil_version': getattr(b05.psutil, '__version__', None),
        'test_dataset_name': b05.DATASET_NAME, 'model_folder': str(model_folder),
        'dataset_id': args.dataset_id, 'trainer_name': TRAINER_NAME, 'seed': SEED,
        'training_pool_size': args.pool, 'training_epochs': 150, 'plans': PLANS,
        'configuration': CONFIGURATION, 'folds': list(args.folds), 'checkpoint': CHECKPOINT,
        'checkpoint_file_sizes_bytes': {str(fold): path.stat().st_size for fold, path in checkpoints.items()},
        'step_size': 0.5, 'use_mirroring': True, 'use_gaussian': True,
        'device': args.device, 'case_limit': args.case_limit, 'predictions_dir': str(predictions_dir),
        'test_image_count': len(source_sizes), 'case_ids': list(source_sizes),
        'warmup_images': args.warmup_images, 'latency_repeats': args.latency_repeats,
        'throughput_repeats': args.throughput_repeats,
        'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
        'nnunet_default_num_processes': default_num_processes,
        'preprocessing_workers': b05.PREPROCESSING_WORKERS, 'export_workers': b05.EXPORT_WORKERS,
        'nnunet_compile': env.get('nnUNet_compile'),
        'mps_fallback_enabled': env.get('PYTORCH_ENABLE_MPS_FALLBACK'),
        'host': platform.node(), 'platform': platform.platform(), 'cpu_model': b05.cpu_model(),
        'throughput_definition': b05.THROUGHPUT_DEFINITION,
        'latency_definition': 'Synchronized predict_logits_from_preprocessed_data call over all '
                              'requested folds (as experiment 05), including per-fold state-dict '
                              'loading and transfers; initialization, preprocessing and export excluded.',
        'process_tree_memory_scope': b05.CHILD_MEMORY_SCOPE,
        'energy': None, 'energy_note': 'No energy telemetry collected.',
    }
    b05.write_json(settings_path, settings)
    started_run = time.monotonic()
    try:
        if args.mode == 'full':
            first_case_id = next(iter(source_sizes))
            with b05.staged_inputs(case_lists[:1]) as single_input:
                single = run_cli_prediction(
                    args, single_input, predictions_dir / f'single_case_{args.device}',
                    {first_case_id: source_sizes[first_case_id]},
                    output_dir / f'single_case_{args.device}.log',
                    output_dir / f'single_case_{args.device}.json', env, 'single_case_process_cold')
            print(f'Process-cold single case {first_case_id}: {single["wall_seconds"]:.3f}s', flush=True)
            per_image_rows, summary, predictor_details = measure_latency(
                args, device, model_folder, case_lists, source_sizes)
            settings.update(predictor_details)
            b05.write_csv(output_dir / f'inference_per_image_{tag}.csv', per_image_rows)
            b05.write_csv(output_dir / f'inference_summary_{tag}.csv', [summary])
            print(f'Warmed latency: median={summary["median_seconds"]:.4f}s, '
                  f'mean={summary["mean_seconds"]:.4f}s', flush=True)
            gc.collect()
            if device.type == 'mps':
                torch.mps.empty_cache()

        def run_batches(input_dir):
            throughput_rows = []
            if args.mode == 'full':
                passes = [(f'repeat{r}', r, False) for r in range(1, args.throughput_repeats + 1)]
                passes.append(('probabilities', None, True))
            elif args.mode == 'single':
                passes = [('probabilities', None, True)]
            else:
                passes = [('repeat1', 1, False)]
            for name, repeat, save_probabilities in passes:
                stem = f'{args.device}_{name}'
                timing_path = output_dir / f'batch_{stem}.json'
                record = run_cli_prediction(
                    args, input_dir, predictions_dir / f'predictions_{stem}', source_sizes,
                    output_dir / f'batch_{stem}.log', timing_path, env,
                    'batch_throughput' if repeat else 'probabilities_untimed_for_comparison',
                    repeat, save_probabilities)
                wall_seconds = record['wall_seconds']
                throughput_rows.append({
                    'pass': name, 'pool': args.pool, 'folds': folds_tag(args.folds),
                    'device': args.device, 'save_probabilities': save_probabilities,
                    'case_count': len(source_sizes), 'batch_wall_seconds': wall_seconds,
                    'batch_average_seconds_per_image': wall_seconds / len(source_sizes),
                    'images_per_second': len(source_sizes) / wall_seconds,
                    'process_tree_peak_rss_mib': record['process_tree_peak_rss_mib'],
                    'process_tree_memory_status': record['process_tree_memory_status'],
                    'timing_json': timing_path.name,
                })
                b05.write_csv(output_dir / f'inference_throughput_{tag}.csv', throughput_rows)
                print(f'Batch {name}: {wall_seconds:.3f}s / {len(source_sizes)} images', flush=True)

        if args.case_limit is None:
            run_batches(images_dir)
        else:
            with b05.staged_inputs(case_lists) as batch_input:
                run_batches(batch_input)
    except BaseException as error:
        settings.update(status='failed', error=f'{type(error).__name__}: {error}')
        b05.write_json(settings_path, settings)
        raise
    settings['status'] = 'completed'
    settings['benchmark_wall_seconds'] = time.monotonic() - started_run
    b05.write_json(settings_path, settings)


if __name__ == '__main__':
    main()
