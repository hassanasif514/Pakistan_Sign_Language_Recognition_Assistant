# Pakistan_Sign_Language_Recognition_Assistant

## An AI-based Pakistan Sign Language (PSL) recognition system that uses hand landmark extraction and machine learning models to recognise Urdu alphabet gestures and convert them into text in real time.

## Asad Khan

- non augmented dataset is in processed_dataset/features.csv
- augmented dataset is in processed_dataset/augmented_features.csv.
- dataset_extraction/visualisation folder has code that i used for my own debugging and understanding.
- raw_datasets folder has the data in json format.
- the dataset_extraction folder has a file named prepare_dataset.py which extracts the dataset from the json files and created features.csv. and it also has a file name augment_dataset.py which takes data from features.csv and adds augmentations and then saves in separate file called augmented_features.csv.
- the camera_pipeline.py takes the image and converts to the targeted format as needed by our model, some changes might be necessary depending upon any further changes made to the dataset such as Z-score normalisation.

## new dataset UAlpha

- the processed_dataset/ualpha contains the processed data.
- it has a group_id to help you wiht data leakage during splitting, class_id for identifying class, handedness for whether its a left hand or right hand (the left hands are already mirrored to right hand no need to do it agian, its jsut for identificaton purposes or incase you wanna train only onright hand). is_original shows whether the image is original or augmented. you may avoid these cols during training, they are jsut meta data. the rest of cols are same. (again u may wanna use z-score normalization).
- the processed_dataset/ualpha also contains the class_id mappings that you may wanna use for showing the urdu alphabet in urdu form or whatever.
-

## Hassan

### Brief description

Machine learning models are implemented for Pakistan Sign Language using UAlpah dataset. Note that prevously we used OpenPose dataset, which now is being used as an additional training data in the combined dataser experiments to determine whether increased data diversity improves model accuracy and generalisation.

### Installing requirements and executing

python -m pip install -r requirements.txt
python -m model_training.split_data
python -m model_training.train_models --include-combined --workers 2
python -m model_training.diagnostics
python -m model_training.test_models  
python -m model_training.export_model
python -m model_training.check_pipeline
python -m model_training.feature_importance

- Use `--workers 1` if system memory is limited.

### Data

- The exact duplicate samples were removed
- 57 numerical features were used as input and `class_id` as the target.
- Exclude metadata columns from model inputs.
- Data
- Data was split on group_id (signer based splitting). This prevented data leakage.
- Use `is_original` to distinguish original and augmented samples.
- Three fold grouped cross-validation.

### Dataset Splitting

| Partition  | Signer Groups |
| ---------- | ------------- |
| Training   | 58            |
| Validation | 13            |
| Testing    | 13            |

Three-fold GroupKFold cross-validation is used for hyperparameter
tuning, with random seed 42 for reproducibility.

Gaaf is evaluated separately using held-out signer groups, and the
same mixed-provenance Gaaf training samples are retained in both
augmentation conditions.

### Results

| Model         | UAlpha Original | UAlpha Augmented | Combined Original | Combined Augmented |
| ------------- | --------------- | ---------------- | ----------------- | ------------------ |
| KNN           | 89.70%          | 90.20%           | 90.20%            | 90.70%             |
| Tuned KNN     | 89.20%          | 90.45%           | 88.94%            | 91.46%             |
| Random Forest | 92.71%          | 93.22%           | 90.95%            | 91.46%             |
| SVM           | 93.72%          | 93.22%           | 92.71%            | 93.97%             |

SVM Combined Augmented achieved the highest observed test accuracy
of 93.97%.

### View Results

```powershell
Import-Csv .\signer_results\validation_comparison.csv | Format-Table -AutoSize
Import-Csv .\signer_results\test_comparison.csv | Format-Table -AutoSize
Import-Csv .\signer_results\rf_feature_importance.csv | Format-Table -AutoSize
```

# PSL Recognition Assistant – Module Structure and Generated Files

## 1. Python Files

All classical machine learning implementation files are located in
the `model_training/` directory.

| File                    | Purpose                                                                                                                  |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `__init__.py`           | Identifies the directory as a Python package.                                                                            |
| `split_data.py`         | Removes duplicates, performs signer-based splitting, creates augmentation conditions and defines cross-validation folds. |
| `train_models.py`       | Trains models, applies Z-score normalisation, performs hyperparameter tuning and selects the best model.                 |
| `diagnostics.py`        | Performs dataset auditing and feature ablation.                                                                          |
| `evaluate.py`           | Provides common evaluation metrics, classification reports and confusion matrices for classical models and MLP.          |
| `test_models.py`        | Evaluates trained models on held-out signer groups.                                                                      |
| `export_model.py`       | Exports the selected trained model and associated metadata.                                                              |
| `check_pipeline.py`     | Verifies dataset integrity, data leakage prevention, class coverage and model compatibility.                             |
| `feature_importance.py` | Ranks the 57 input features based on Random Forest feature importance.                                                   |
| `requirements.txt`      | Contains the required Python dependencies.                                                                               |

## 2. Execution Order

Run the following commands from the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m model_training.split_data
python -m model_training.train_models --include-combined --workers 2
python -m model_training.diagnostics
python -m model_training.test_models
python -m model_training.export_model
python -m model_training.check_pipeline
python -m model_training.feature_importance
```

Remove `--include-combined` to train exclusively on UAlpha.

## 3. Generated Directories

The implementation generates three main directories:

```text
processed_dataset/
└── signer_splits/

signer_models/

signer_results/
├── validation/
└── test/
```

| Directory                          | Purpose                                                   |
| ---------------------------------- | --------------------------------------------------------- |
| `processed_dataset/signer_splits/` | Prepared training, validation and testing datasets.       |
| `signer_models/`                   | Trained machine learning models and deployment metadata.  |
| `signer_results/`                  | Experimental results, evaluation metrics and diagnostics. |

## 4. Dataset Splits

Location: `processed_dataset/signer_splits/`

Generated by `split_data.py`.

| File                        | Purpose                                                                    |
| --------------------------- | -------------------------------------------------------------------------- |
| `train_original.csv`        | Original-condition training samples.                                       |
| `train_augmented.csv`       | Original and augmented training samples.                                   |
| `validation.csv`            | Validation samples used for model selection.                               |
| `test.csv`                  | Held-out samples used for testing.                                         |
| `validation_gaaf_mixed.csv` | Separate Gaaf validation samples.                                          |
| `test_gaaf_mixed.csv`       | Separate Gaaf testing samples.                                             |
| `class_id_mapping.csv`      | Maps numerical class IDs to English and Urdu labels.                       |
| `cv_folds.json`             | Defines signer groups for three-fold cross-validation.                     |
| `feature_columns.json`      | Stores the names and order of all 57 input features.                       |
| `split_info.json`           | Contains dataset statistics, splitting information and source fingerprint. |
| `split_manifest.csv`        | Records the assigned partition of each sample.                             |

## 5. Trained Models

Location: `signer_models/`

Generated by `train_models.py` and `export_model.py`.

Four classifier configurations are trained on four dataset
configurations, producing 16 trained candidate models.

| Model         | UAlpha Original | UAlpha Augmented | Combined Original | Combined Augmented |
| ------------- | --------------- | ---------------- | ----------------- | ------------------ |
| KNN           | Yes             | Yes              | Yes               | Yes                |
| Tuned KNN     | Yes             | Yes              | Yes               | Yes                |
| SVM           | Yes             | Yes              | Yes               | Yes                |
| Random Forest | Yes             | Yes              | Yes               | Yes                |

### Naming Convention

```text
<model>_<dataset>_<augmentation>.joblib
```

Examples:

| File                                  | Description                                               |
| ------------------------------------- | --------------------------------------------------------- |
| `knn_baseline_ualpha_original.joblib` | KNN with K=5 trained on UAlpha original condition.        |
| `knn_tuned_ualpha_augmented.joblib`   | Tuned KNN trained on augmented UAlpha.                    |
| `svm_ualpha_augmented.joblib`         | SVM trained on augmented UAlpha.                          |
| `svm_combined_augmented.joblib`       | SVM trained on both augmented datasets.                   |
| `rf_combined_original.joblib`         | Random Forest trained on the combined original condition. |
| `rf_ualpha_augmented.joblib`          | Random Forest trained on augmented UAlpha.                |

Joblib files store fitted machine learning models so predictions
can be made without retraining.

KNN and SVM models also contain their fitted `StandardScaler`.

### Deployment Files

| File                   | Purpose                                                    |
| ---------------------- | ---------------------------------------------------------- |
| `psl_model.joblib`     | Final selected classical model for deployment.             |
| `selection.json`       | Records the selected model and selection criteria.         |
| `export_info.json`     | Contains export information and dependency versions.       |
| `feature_columns.json` | Defines the required input feature order.                  |
| `class_id_mapping.csv` | Converts predicted class IDs into Urdu and English labels. |
| `labels.json`          | Stores all supported class IDs.                            |

Model selection is based on validation macro F1-score rather than
final test accuracy. Combined models remain exploratory because
cross-dataset signer overlap and coordinate compatibility have
not been fully verified.

## 6. Experimental Results

Location: `signer_results/`

### Main Evaluation Files

| File                        | Purpose                                                                                      |
| --------------------------- | -------------------------------------------------------------------------------------------- |
| `validation_comparison.csv` | Training accuracy, cross-validation scores, validation metrics and selected hyperparameters. |
| `test_comparison.csv`       | Testing accuracy, precision, recall, F1-score and generalisation gap.                        |
| `grid_search.csv`           | Consolidated hyperparameter tuning results.                                                  |
| `per_signer.csv`            | Evaluation performance for individual signer groups.                                         |
| `gaaf_mixed_results.csv`    | Separately reported Gaaf recall.                                                             |

### Diagnostic Files

| File                                           | Purpose                                                                |
| ---------------------------------------------- | ---------------------------------------------------------------------- |
| `data_audit.csv`                               | Original, augmented and duplicate sample statistics.                   |
| `feature_ablation.csv`                         | Compares landmark coordinates, finger angles and all 57 features.      |
| `orientation_probe.csv`                        | Investigates OpenPose coordinate reflection for combined experiments.  |
| `rf_feature_importance.csv`                    | Consolidated feature importance rankings for all Random Forest models. |
| `rf_ualpha_original_feature_importance.csv`    | Feature importance for original UAlpha Random Forest.                  |
| `rf_ualpha_augmented_feature_importance.csv`   | Feature importance for augmented UAlpha Random Forest.                 |
| `rf_combined_original_feature_importance.csv`  | Feature importance for combined original Random Forest.                |
| `rf_combined_augmented_feature_importance.csv` | Feature importance for combined augmented Random Forest.               |

### Intermediate Training Files

| File Pattern     | Purpose                                                                        |
| ---------------- | ------------------------------------------------------------------------------ |
| `*_progress.csv` | Records completed model configurations during training.                        |
| `*_grid.csv`     | Records hyperparameter search results for an individual dataset configuration. |

These files document training progress and provide evidence for
hyperparameter selection.

## 7. Detailed Validation and Testing Results

Locations:

```text
signer_results/validation/
signer_results/test/
```

Each trained model generates four evaluation files in each directory.

| File Pattern         | Purpose                                                 |
| -------------------- | ------------------------------------------------------- |
| `*_class_report.csv` | Precision, recall, F1-score and support for each class. |
| `*_confusion.csv`    | Numerical confusion matrix.                             |
| `*_confusion.png`    | Visual representation of the confusion matrix.          |
| `*_predictions.csv`  | Actual and predicted class IDs for individual samples.  |

### Classification Report

Measures performance for each individual Urdu alphabet sign
rather than relying only on overall model accuracy.

### Confusion Matrix

Shows which signs are correctly classified and which signs are
incorrectly predicted as other classes.

### Predictions File

Records individual predictions, allowing misclassified samples
to be identified and investigated.

### Number of Generated Files

- 16 trained candidate models.
- 2 evaluation partitions (validation and testing).
- 4 detailed evaluation files per model per partition.

Total detailed evaluation files:

16 x 2 x 4 = 128 files

This excludes trained models, dataset splits, intermediate logs
and diagnostic results.

## 8. Viewing Results in PowerShell

### Training and Validation Results

```powershell
Import-Csv .\signer_results\validation_comparison.csv | Format-Table -AutoSize
```

### Testing Results

```powershell
Import-Csv .\signer_results\test_comparison.csv | Format-Table -AutoSize
```

### Random Forest Results

```powershell
Import-Csv .\signer_results\test_comparison.csv | Where-Object {$_.model -eq "rf"} | Format-Table -AutoSize
```

### Random Forest Selected Hyperparameters

```powershell
Import-Csv .\signer_results\validation_comparison.csv | Where-Object {$_.model -eq "rf"} | Format-List name,parameters,cv_f1,train_accuracy,f1
```

### Random Forest Feature Importance

```powershell
Import-Csv .\signer_results\rf_feature_importance.csv | Format-Table -AutoSize
```

### Feature Ablation

```powershell
Import-Csv .\signer_results\feature_ablation.csv | Format-Table -AutoSize
```

### Dataset Splitting Information

```powershell
Get-Content .\processed_dataset\signer_splits\split_info.json
```

### Selected Model

```powershell
Get-Content .\signer_models\selection.json
```

### Selected Model Confusion Matrix

```powershell
Invoke-Item .\signer_results\test\svm_ualpha_augmented_confusion.png
```

### 9. Important Files for Analysis

| Objective                                   | File                                                  |
| ------------------------------------------- | ----------------------------------------------------- |
| Check final accuracy                        | `test_comparison.csv`                                 |
| Investigate overfitting and underfitting    | `validation_comparison.csv` and `test_comparison.csv` |
| Verify signer-level data leakage prevention | `split_manifest.csv`                                  |
| Check hyperparameter selection              | `grid_search.csv`                                     |
| Investigate augmentation effectiveness      | `validation_comparison.csv`                           |
| Compare UAlpha and combined datasets        | `validation_comparison.csv`                           |
| Compare coordinates and angles              | `feature_ablation.csv`                                |
| Identify important Random Forest features   | `rf_feature_importance.csv`                           |
| Investigate misclassified signs             | Confusion matrices                                    |
| Check individual class performance          | Classification reports                                |
| Identify the selected model                 | `selection.json`                                      |
| Use the trained model for predictions       | `psl_model.joblib`                                    |

## 10. Purpose of Generated Files

The generated files support:

- Reproducible machine learning experiments.
- Signer-level data leakage prevention.
- Original versus augmented dataset comparison.
- UAlpha versus combined dataset comparison.
- Hyperparameter tuning and model selection.
- Overfitting and underfitting analysis.
- Feature ablation and feature importance analysis.
- Individual class and signer performance evaluation.
- Fair comparison between classical models and MLP (Shoaib).
- Model deployment and integration.
