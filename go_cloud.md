# แผนการย้ายระบบ Training อัตโนมัติขึ้น Google Cloud (Cloud Run Jobs)

เอกสารนี้สรุปสถาปัตยกรรม ประมาณการค่าใช้จ่าย สิ่งที่ต้องปรับแก้ในโค้ด และขั้นตอนคำสั่ง `gcloud` สำหรับรัน training pipeline ของโปรเจ็ค `MLOps-project-1` แบบอัตโนมัติบน Google Cloud Platform (GCP)

---

## 1. ภาพรวมสถาปัตยกรรมที่แนะนำ

Training pipeline ปัจจุบันเป็นงาน **CPU-only** (Ridge + LightGBM + DuckDB) และเป็นแบบ **stateless** (ดึงประวัติจาก Hugging Face Dataset → สร้าง dataset 7 เมือง → เทรน/คัดเลือกแชมเปี้ยน → push โมเดลขึ้น Hugging Face Model Hub)

ดังนั้นรูปแบบที่เหมาะที่สุดและประหยัดที่สุดคือ **Cloud Run Jobs + Cloud Scheduler** โดยยังคงใช้ Hugging Face Dataset & Model Hub เป็นตัวกลาง ทำให้ `hourly_job`, Streamlit Dashboard และ GitHub Pages ทำงานต่อได้ทันทีโดยไม่ต้องแก้โค้ดส่วน serving:

```text
Cloud Scheduler (cron)
   │
   ▼
Cloud Run Job (2 vCPU, 4 GiB RAM, timeout 30m)
   ├── 1. pm25_ops.storage.hf_history pull   (จาก HF_DATASET_REPO)
   ├── 2. pm25_ops.ingestion.stations build-dataset (ครบ 7 เมืองที่ active)
   ├── 3. pm25_ops.monitoring.drift + continuous_train / hub_registry train
   └── 4. pm25_ops.modeling.hub_registry push (ขึ้น PM25_MODEL_REPO)
```

---

## 2. เปรียบเทียบตัวเลือก & ประมาณการค่าใช้จ่าย

อิงจาก workload ปัจจุบัน (7 เมือง × 2 horizons `+6h/+24h`, ใช้เวลาราว **5–15 นาที/รอบ**, RAM ~2–4 GiB):

| ตัวเลือก | ลักษณะการทำงาน | ค่าใช้จ่ายโดยประมาณ (USD/เดือน) | ความเหมาะสม |
|---|---|---|---|
| **1. Cloud Run Jobs + Cloud Scheduler** *(แนะนำ)* | Serverless container รันจบแล้วปิดทันที คิดเงินตามวินาที | **$0/เดือน** *(อยู่ใน Always Free Tier)* + Artifact Registry ~$0–$0.10/เดือน | **ดีที่สุด** ไม่ต้องดูแล VM ไม่มีค่าเปิดเครื่องทิ้งไว้ |
| **2. Compute Engine VM (`e2-medium`)** | VM 2 vCPU / 4 GB RAM (`asia-southeast1`) | เปิด 24/7: **~$19–$30/เดือน** (Spot/On-Demand)<br>เปิดเฉพาะตอนเทรน (4 ชม./เดือน): **~$0.10–$0.20/เดือน** + Disk ~$0.40/เดือน | เหมาะเมื่ออยากเปิด MLflow Server ค้างไว้ หรือเทรนนาน > 1 ชม. |
| **3. Vertex AI Custom Training** | Managed ML Training / Pipelines | แพงกว่า Cloud Run Jobs และตั้งค่าซับซ้อนกว่า | เหมาะเมื่อขยับไปใช้ GPU / Deep Learning ในอนาคต |

### รายละเอียดโควตาฟรี (Always Free Tier) สำหรับ Cloud Run Jobs
- **Cloud Run Jobs (Tier 1 region เช่น `us-central1`):** ฟรี **240,000 vCPU-seconds** และ **450,000 GiB-seconds** ต่อเดือน
  - คำนวณจริง (2 vCPU / 4 GiB RAM, รันสัปดาห์ละ 1 ครั้ง × 10 นาที = 2,400 วินาที/เดือน): ใช้ **4,800 vCPU-sec** และ **9,600 GiB-sec** (~2% ของโควตาฟรี)
  - แม้วิ่งทุกวันวันละ 10 นาทีก็ยังใช้ ~36,000 vCPU-sec / 72,000 GiB-sec (**ยังฟรี $0/เดือน**)
- **Cloud Scheduler:** ฟรี 3 jobs / billing account / เดือน
- **Secret Manager:** ฟรี 6 active secret versions / เดือน
- **Artifact Registry:** ฟรี 0.5 GB แรก (ส่วนเกิน ~$0.10/GB/เดือน)
- **ข้อควรระวัง:** GCP ต้องผูก Billing Account / บัตรเครดิตเพื่อเปิดใช้งาน แนะนำให้ตั้ง **Budget Alert** (เช่น $1–$5) และตั้ง cleanup policy ลบ Docker image เก่าใน Artifact Registry เพื่อคุมขนาดไม่ให้เกิน 0.5 GB

---

## 3. สิ่งที่ต้องเพิ่มและปรับแก้ใน Repository

โค้ด Python หลักใน `src/pm25_ops/` ไม่จำเป็นต้องแก้ไข เพราะรองรับ `HF_DATASET_REPO`, `PM25_MODEL_REPO`, และ `HF_TOKEN` ผ่าน environment variables อยู่แล้ว สิ่งที่ต้องเพิ่มมี 3 ส่วน:

### 3.1 สร้าง `docker/Dockerfile.train`
แยกออกจาก `docker/Dockerfile.api` (FastAPI) และ `docker/Dockerfile.space` (slim dashboard):

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 จำเป็นสำหรับ LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY scripts/run_train_job.sh ./scripts/run_train_job.sh

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[monitoring]" \
    && chmod +x ./scripts/run_train_job.sh \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["./scripts/run_train_job.sh"]
```

### 3.2 สร้าง `scripts/run_train_job.sh`
รวมขั้นตอนจาก `.github/workflows/retrain_champions.yml` และ `.github/workflows/continuous_train.yml` โดยเลือกโหมดผ่าน `TRAIN_MODE` (`retrain` หรือ `continuous_train`):

```bash
#!/usr/bin/env bash
set -euo pipefail

TRAIN_MODE="${TRAIN_MODE:-retrain}"          # retrain | continuous_train
MODEL_REPO="${PM25_MODEL_REPO:-${HF_MODEL_REPO:-}}"

if [ -z "${HF_DATASET_REPO:-}" ] || [ -z "${MODEL_REPO:-}" ]; then
  echo "ERROR: HF_DATASET_REPO and PM25_MODEL_REPO must be set." >&2
  exit 1
fi

mkdir -p data/processed data/ledgers data/reports artifacts/models

echo "[1/4] Pulling DuckDB history from ${HF_DATASET_REPO}..."
python -m pm25_ops.storage.hf_history pull --db-path data/pm25_ops.duckdb

echo "[2/4] Building per-city training datasets..."
CITIES=$(python -c "from pm25_ops.config import active_city_ids; print(' '.join(active_city_ids()))")
for city in $CITIES; do
  python -m pm25_ops.ingestion.stations build-dataset \
    --city "$city" --db-path data/pm25_ops.duckdb --output-dir data/processed \
    || echo "WARN: $city skipped (insufficient rows)."
done

echo "[3/4] Running training mode=${TRAIN_MODE}..."
python -m pm25_ops.modeling.hub_registry pull \
  --repo-id "$MODEL_REPO" --model-dir artifacts/models || true

if [ "$TRAIN_MODE" = "continuous_train" ]; then
  python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ["HF_DATASET_REPO"],
    repo_type="dataset",
    local_dir="data",
    token=os.environ.get("HF_TOKEN") or None,
    allow_patterns=["ledgers/*"],
)
PY
  python -m pm25_ops.monitoring.drift --ledger-dir data/ledgers --output-dir data/reports
  python -m pm25_ops.modeling.continuous_train \
    --cities $CITIES \
    --horizons 6 24 \
    --mlflow-tracking-uri ./mlruns \
    --report-dir data/reports \
    --model-dir artifacts/models \
    ${FORCE_RETRAIN:+--force}
else
  python -m pm25_ops.modeling.hub_registry train \
    --horizons 6 24 --skip-missing \
    --data-dir data/processed --model-dir artifacts/models
fi

echo "[4/4] Publishing champions to ${MODEL_REPO}..."
if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARN: HF_TOKEN not set; skipping push."
  exit 0
fi
python -m pm25_ops.modeling.hub_registry push \
  --repo-id "$MODEL_REPO" --model-dir artifacts/models

echo "Training job completed successfully."
```

### 3.3 ปรับ GitHub Actions (เมื่อย้ายขึ้น GCP แล้ว)
- **ปิด `on.schedule` ซ้ำซ้อน** ใน `.github/workflows/retrain_champions.yml` และ `.github/workflows/continuous_train.yml` (เหลือไว้แค่ `workflow_dispatch` สำหรับกดรันฉุกเฉิน)
- *(ทางเลือก)* เพิ่ม `.github/workflows/deploy_train_image.yml` สำหรับ build & push `docker/Dockerfile.train` ขึ้น Artifact Registry อัตโนมัติเมื่อ push ขึ้น `main` โดยใช้ **Workload Identity Federation (WIF)** แทนการเก็บ Service Account JSON key

---

## 4. ขั้นตอนตั้งค่าบน Google Cloud (ทำครั้งเดียว)

กำหนดค่าตัวแปรเริ่มต้น:

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"               # Tier 1 region สำหรับ Always Free Tier
export REPO_NAME="pm25-ops"
export IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/pm25-train:latest"
export HF_DATASET_REPO="your-user/thailand-pm25-history"
export PM25_MODEL_REPO="your-user/thailand-pm25-models"
```

### ขั้นที่ 1: เปิดใช้งาน API ที่จำเป็น
```bash
gcloud config set project "$PROJECT_ID"
gcloud services enable \
  run.googleapis.com \
  cloudscheduler.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  cloudbuild.googleapis.com
```

### ขั้นที่ 2: สร้าง Artifact Registry และ Build Docker Image
```bash
gcloud artifacts repositories create "$REPO_NAME" \
  --repository-format=docker \
  --location="$REGION" \
  --description="PM2.5 MLOps training images"

# Build บน Cloud Build (ไม่ต้องมี Docker ในเครื่อง)
gcloud builds submit \
  --region="$REGION" \
  --config=- . <<EOF
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-f', 'docker/Dockerfile.train', '-t', '${IMAGE_URI}', '.']
images:
  - '${IMAGE_URI}'
EOF
```

### ขั้นที่ 3: เก็บ `HF_TOKEN` ใน Secret Manager และสร้าง Service Account
```bash
printf "%s" "hf_your_write_token" | gcloud secrets create hf-token --data-file=-

gcloud iam service-accounts create pm25-trainer-sa \
  --display-name="PM2.5 Cloud Run Trainer"

SA_EMAIL="pm25-trainer-sa@${PROJECT_ID}.iam.gserviceaccount.com"

# สิทธิ์อ่าน Secret
gcloud secrets add-iam-policy-binding hf-token \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor"

# สิทธิ์ให้ Cloud Scheduler สั่งรัน Cloud Run Job
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/run.invoker"
```

### ขั้นที่ 4: สร้าง Cloud Run Job และทดสอบรันจริง
```bash
gcloud run jobs create pm25-weekly-retrain \
  --image="$IMAGE_URI" \
  --region="$REGION" \
  --service-account="$SA_EMAIL" \
  --cpu=2 \
  --memory=4Gi \
  --task-timeout=30m \
  --max-retries=1 \
  --set-env-vars="TRAIN_MODE=retrain,HF_DATASET_REPO=${HF_DATASET_REPO},PM25_MODEL_REPO=${PM25_MODEL_REPO}" \
  --set-secrets="HF_TOKEN=hf-token:latest"

# ทดสอบรันทันทีและดู log
gcloud run jobs execute pm25-weekly-retrain --region="$REGION" --wait
```

### ขั้นที่ 5: ตั้งเวลาอัตโนมัติด้วย Cloud Scheduler
```bash
# รันทุกวันจันทร์ 03:00 UTC (10:00 เวลาไทย)
gcloud scheduler jobs create http pm25-weekly-retrain-schedule \
  --location="$REGION" \
  --schedule="0 3 * * 1" \
  --time-zone="UTC" \
  --uri="https://${REGION}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/${PROJECT_ID}/jobs/pm25-weekly-retrain:run" \
  --http-method=POST \
  --oauth-service-account-email="$SA_EMAIL"
```

---

## 5. Checklist ก่อนสลับขึ้น Production

- [ ] ตั้ง **GCP Billing Budget Alert** ที่ $1–$5 พร้อมแจ้งเตือนอีเมล
- [ ] ตั้ง **Artifact Registry Cleanup Policy** เก็บเฉพาะ 2–3 image ล่าสุดไม่ให้เกินโควตาฟรี 0.5 GB
- [ ] ทดสอบ `gcloud run jobs execute pm25-weekly-retrain --wait` จนจบและตรวจว่า `artifacts/models/registry.json` บน Hugging Face Model Hub อัปเดตจริง
- [ ] ตรวจว่า `hourly_score.yml` และ Streamlit Dashboard ดึงโมเดลที่เพิ่ง push ได้ปกติ
- [ ] ปิด `on.schedule` ใน `.github/workflows/retrain_champions.yml` (และ/หรือ `continuous_train.yml`) เพื่อไม่ให้รันซ้ำกับ Cloud Scheduler
