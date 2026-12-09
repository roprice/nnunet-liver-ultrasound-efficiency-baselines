# Low-cost liver mass detection on ultrasound: an efficiency study

This study reports resource-efficient baselines for using 2D nnU-Net to train models to detect liver masses on static, B-mode ultrasound imagery.

The study is motivated by the growing global need for affordable, accessible liver-cancer screening, with a vision for addressing that need by pairing medical-imaging AI with low-cost, handheld ultrasound devices.

It thus explores cost-efficiencies in these areas of liver-mass detection deep learning: 

- Training data acquisition cost
- Development-effort cost
- Model-training cost
- Model-deployability cost
- Energy and carbon footprint cost

Each cost is addressed in the study to varying degrees, either by direct experiments or study methodology, and documented on this repository and the accompanying paper in a way that supports reproducibility.

This study trains 2D PlainConvUNet on the Annotated Ultrasound Liver images and establishes malignant-mass detection baselines across training budgets and training-set sizes; prediction / inference benchmarks are tested on GPU and consumer devices. Ablation studies examine whether deviating from nnU-Net augmentation defaults affect detection rates at a relatively low cost.

External testing against the SMC-LUD liver ultrasound dataset assess whether the AUL-trained models are "generalizable", ie whether they work elsewhere. Because SMC-LUD has multiple images per patient (unlike AUL), testing against it helps assess whether the detection accuracy of models trained in this study benefit if multiple images for a given patient are acquired, as is current practice. Its physical measurements, which AUL lacks, allow us to report performance on small malignant masses.

The study log documents progress, registers predictions of experiment outcomes, and tracks development effort in hours.

Literature reviewed and cited is documented here: [Literature review](./literature_review/README.md)

Models are available for download here: https://huggingface.co/rhpg/low-cost-liver-mass-detection-on-ultrasound/

The research article is here: [to be added]
