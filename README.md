# IoT Human Activity Recognition (HAR) — ML, DL & Crypto

**Student:** Zainab Afzal  
**Module:** CYS6002-20 - Securing the Internet of Things  
**Kaggle Notebook:** [View Live Notebook on Kaggle](https://www.kaggle.com/code/zaynaabafzal/iot-har-ml-dl-zainab)  
**Assigned Classical ML Model:** Logistic Regression (`logistic_regression`)  
**Assigned Experimental Scenario:** Scenario 4 - Cross-User Evaluation (Leave-One-Teammate-Out)  
**Assigned Deep Learning Model:** ResNet-Tabular (`resnet_tabular`) - Scenario 5

## Repository Structure
- `01_Data_Processing/` - Sensor Logger ZIP-to-CSV preprocessing (`code.py`), dataset consolidation (`merge_master.py`), cleaned activity CSVs, and `Zainab_Private_Dataset.csv`.
- `02_ML_Testing/` - Stage 1 baseline evaluation (`run_team_model_stage1.py`), Scenario 4 Cross-User LOUO experiments (`run_scenario4_zainab.py`), private dataset, and evaluation outputs.
- `03_Deep_Learning/` - Scenario 5 PyTorch ResNet-Tabular benchmark (`run_scenario5_dl.py`), evaluation charts/CSV (`outputs_scenario5/`), and saved `.pt` model weights (`saved_models/`).

## Scenario 5 Deep Learning Summary (ResNet-Tabular)
| Split | Label Accuracy | Exact Subset Accuracy | Precision | Recall | Micro F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Public → Private (Cross-App)** | 0.7605 | 0.0016 | 0.5473 | 0.2044 | 0.2976 | 65.85s |
| **Private Only (80/20 Local)** | 0.8480 | 0.4099 | 0.7382 | 0.5988 | 0.6612 | 27.70s |

## Datasets
- **Public Dataset:** ExtraSensory 14-label cleaned dataset (`extrasensory_14labels_clean.csv`) — linked via team Google Drive.
- **Private Dataset:** Team Sensor Logger recordings (`our_team_sensor_logger_final.csv`) & personal dataset (`Zainab_Private_Dataset.csv`).
