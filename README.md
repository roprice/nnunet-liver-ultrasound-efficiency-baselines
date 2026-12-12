# Low-cost liver mass detection on ultrasound: a deep-learning efficiency study

This study reports resource-efficient baselines for using 2D nnU-Net to train models to detect liver masses on static, B-mode ultrasound imagery.

The study is motivated by the growing global need for affordable, accessible liver-cancer screening, with a vision for addressing that need by pairing medical-imaging AI with low-cost, handheld ultrasound devices.

It thus explores cost-efficiencies in these areas of liver-mass detection deep learning: 

- Training data  
- Development effort 
- Model training 
- Deployment (model size, inference speed and energy)
- Energy and carbon footprint

Each cost is addressed in the study to varying degrees, either by direct experiments or study methodology, and documented in this repository and the accompanying article in a way that supports reproducibility.

This study trains 2D PlainConvUNet on the `Annotated Ultrasound Liver images` (AUL) and establishes malignant-mass detection baselines across training budgets and training-set sizes; inference is benchmarked on NVIDIA GPUs and a consumer laptop. Ablation studies examine whether deviating from nnU-Net augmentation defaults affects detection rates.

External testing against the SMC-LUD liver ultrasound dataset assesses whether the AUL-trained models are generalizable, i.e. whether they work elsewhere. Because SMC-LUD has multiple images per patient (unlike AUL), testing against it helps assess whether the detection of models trained in this study benefits if multiple images for a given patient are acquired, as is current practice. Its recorded mass sizes, which AUL lacks, allow reporting detection performance on small HCC masses.

The study log documents progress, registers pre-specification of experiment outcomes, and tracks development effort in hours: [Study log](./STUDY_LOG.md)

Literature reviewed and cited is documented here: [Literature review](./literature_review/README.md)



## Reproduce the study

### Regenerate analyses from saved predictions

Start with the [frozen predictions dataset](analysis/predictions_dataset/predictions_dataset.csv), snapshot `eb8bd31e22f0` (schema 5). The [manifest](analysis/predictions_dataset/predictions_dataset_manifest.json) records the snapshot ID and the configurations included, and the [data dictionary](analysis/predictions_dataset/README.md) describes the columns.

The prediction-based analyses for experiments 01–06 use this snapshot. For example, from the repository root, regenerate the experiment 02 detection-rate report without retraining or running inference:

```sh
PYTHONPATH=. python3 -B analysis/02_data_efficiency/detection_rates/detection_rates.py
```

This replaces [`detection_rates.md`](analysis/02_data_efficiency/detection_rates/detection_rates.md) with the regenerated report. Some other analyses also require archived masks, timing logs, or telemetry. The frozen CSV alone is not sufficient to reproduce those outputs.

Experiment 07 keeps its [ensemble predictions](experiment07/analysis/ensemble_predictions.csv) and [comparison report](experiment07/analysis/ensemble_comparison.md) separate from the main snapshot. The CSV provides the per-image ensemble results for checking detection counts. Regenerating the full comparison report also requires the saved ensemble masks, timing logs, and footprint results described in the [experiment 07 runbook](experiment07/runbook.md).

### Rerun the experiments

The runbooks describe the required inputs, software, hardware, and commands for each experiment:

1. [Training efficiency](experiments/01_training_efficiency/training_efficiency_runbook.md)
2. [Data efficiency](experiments/02_data_efficiency/data_efficiency_runbook.md)
3. [Brightness augmentation ablation](experiments/03_augmentation_ablation/augmentation_ablation_runbook.md)
4. [Gaussian-noise augmentation ablation](experiments/04_gaussian_noise_ablation/gaussian_noise_ablation_runbook.md)
5. [Prediction efficiency](experiments/05_prediction_efficiency/prediction_efficiency_runbook.md)
6. [External validation](experiments/06_external_validation/external_validation_runbook.md) and [caliper transcription](experiments/06_external_validation/caliper_transcription_runbook.md)
7. [Five-fold ensembling ablation](experiment07/runbook.md)

[Download the final nnU-Net checkpoints on Hugging Face](https://huggingface.co/rhpg/low-cost-liver-mass-detection-on-ultrasound). These checkpoints support inference without retraining. Intermediate training milestones are not included in that download.

[Milestone checkpoints and other archived run outputs](https://doi.org/10.5281/zenodo.25031487). Milestone checkpoints and other archived run outputs (prediction masks, timing logs, energy telemetry) are archived on Zenodo.

SMC-LUD dataset images must be obtained from the original record.


## Data 

[SMC-LUD dataset](https://doi.org/10.6084/m9.figshare.31112716). The SMC-LUD Figshare record lists CC BY 4.0. The dataset description and accompanying paper specify non-commercial research use only.

[AUL dataset (CC BY 4.0)](https://doi.org/10.5281/zenodo.7272660)




## Licence

Code: [Apache 2.0](./LICENSE). Model weights and predictions: CC BY 4.0. SMC-derived content remains under SMC's non-commercial terms.


## Citation

Price-Gauger, R. (2026). Low-cost liver mass detection on ultrasound: a deep-learning efficiency study. [DOI link to be added]
