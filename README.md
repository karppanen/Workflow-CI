# Workflow CI - Customer Segmentation

Repository ini berisi MLflow Project dan GitHub Actions workflow untuk melakukan training model machine learning secara otomatis.

## Struktur Repository

```text
Workflow-CI
├── .github/workflows/train.yml
└── MLProject
    ├── CustomerSegmentation_preprocessing
    │   ├── customer_segmentation_preprocessed.csv
    │   └── label_mapping.csv
    ├── MLProject
    ├── conda.yaml
    ├── modelling.py
    └── DockerHub.txt
```

## Dataset

Model menggunakan dataset hasil preprocessing dari tahap eksperimen:

```text
MLProject/CustomerSegmentation_preprocessing/customer_segmentation_preprocessed.csv
```

Fitur yang digunakan:

- `age_scaled`
- `total_salary_idr_scaled`
- `total_spending_idr_scaled`
- `frequency_yearly_scaled`

Target:

- `membership_status_label`

## Menjalankan MLProject Secara Lokal

Install dependency:

```bash
pip install mlflow==2.19.0 pandas==2.2.3 scikit-learn==1.6.0 matplotlib==3.9.3 joblib==1.4.2
```

Jalankan MLflow Project:

```bash
cd MLProject
mlflow run . --env-manager=local
```

## GitHub Actions

Workflow `.github/workflows/train.yml` akan berjalan saat:

- push ke branch `main`
- dijalankan manual melalui `workflow_dispatch`

Workflow akan:

1. Checkout repository
2. Setup Python
3. Install dependency
4. Menjalankan `mlflow run . --env-manager=local`
5. Mengunggah folder `mlruns` sebagai artifact GitHub Actions

Untuk kriteria basic, pastikan workflow berhasil dijalankan.
Untuk kriteria skilled, pastikan artifact `mlruns` terlihat pada halaman GitHub Actions.
