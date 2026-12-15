# เอกสารกรอบงานทางเทคนิค (Technical Framing Dossier): ระบบพยากรณ์ค่าฝุ่น PM2.5 รายชั่วโมงสำหรับกรุงเทพฯ และหลายจังหวัด พร้อมระบบเฝ้าระวัง Drift แบบเรียลไทม์ (Bangkok & Multi-City Hourly PM2.5 Forecast & Live Drift Observability Ops)

> **บทบาทของเอกสาร:** พิมพ์เขียวด้าน R&D และสถาปัตยกรรม MLOps ที่พร้อมลงมือพัฒนาตั้งแต่วันแรก (Day-1) ซึ่งสังเคราะห์จากเอกสารวิจัยที่ผ่านการตรวจสอบแล้วใน [`../research/`](../research/) ออกแบบมาเพื่อผู้เรียนระดับกลาง (`05-06/10`) ที่คล่องตัวกับ Python/`pandas`/`scikit-learn` และกำลังฝึกสร้างระบบ Docker, FastAPI, MLflow, Pandera, Evidently, CI/CD และ Live Observability ตั้งแต่เริ่มต้นบนโครงสร้างพื้นฐานแบบใช้เฉพาะ CPU และไม่ต้องใช้บัตรเครดิต

---

## 1. กรอบภาพรวมเชิงบริหาร (Executive Framing)

- **สายงานและระดับความยาก (Track & Difficulty)**: `MLOps & Production Deployment (Observability & Live Dashboard Focus)` — `05-06/10`
- **วัตถุประสงค์เชิงปฏิบัติการ (Operational Objective)**: สร้างระบบ MLOps แบบครบวงจร (end-to-end) ที่ทำซ้ำได้และเป็นมิตรกับ CPU เพื่อพยากรณ์ความเข้มข้นฝุ่นละออง $\text{PM}_{2.5}$ รายชั่วโมง ($\mu\text{g/m}^3$) ล่วงหน้าที่ระยะเวลา **`+6h`** และ **`+24h`** ในประเทศไทย — เริ่มต้นที่ **กรุงเทพฯ** ใน Level 1 ขยายเป็น **กรุงเทพฯ + เชียงใหม่** ใน Level 2 และปัจจุบันให้บริการ **7 จังหวัดที่เปิดใช้งานจริง** ใน Level 3 (**กรุงเทพฯ, เชียงใหม่, เชียงราย, น่าน, ขอนแก่น, หาดใหญ่, ระยอง**) โดยใช้ค่ามัธยฐานจากสถานีตรวจวัดภาคพื้นดินของกรมควบคุมมลพิษ (PCD) เป็นค่าเป้าหมายจริง (ADR-4) ให้บริการผ่าน **FastAPI** และงาน **GitHub Actions** รายชั่วโมง ปรับเทียบค่าจริงที่ทยอยมาถึงอัตโนมัติ เทรนโมเดลแชมเปียนแบบไร้ pickle ซ้ำทุกสัปดาห์ขึ้น **Hugging Face Hub** และเฝ้าระวัง **ประสิทธิภาพ Prediction-vs-Actual, คำอธิบายสาเหตุการพยากรณ์แบบบวกตรงตัว, ความปลอดภัยช่วงฝุ่นวิกฤต และ Dual-Gate Drift** บนแดชบอร์ดสาธารณะแบบไม่ใช้บัตรเครดิต
- **เป้าหมาย SLA เชิงปฏิบัติการ (Target Operational SLAs)**:
  - **ความหน่วงในการให้บริการพยากรณ์ (Inference Latency)**: Endpoint `POST /predict` ของ FastAPI มีค่า **`p95 < 250 ms`** บนเครื่อง Local (`< 500 ms` บน Container CPU ฟรี)
  - **ความสดใหม่และระยะเวลารันไปป์ไลน์ (Pipeline Freshness & Runtime)**: งาน GitHub Actions รายชั่วโมงสำหรับดึงข้อมูลและสร้างคำทำนายต้องทำงานเสร็จภายใน **`< 3 min`** และมีความหน่วงความสดใหม่ของข้อมูล **`<= 15 min`** หลังขึ้นต้นชั่วโมงใหม่
  - **ความสมบูรณ์ของสัญญาข้อมูล (Data Contract Integrity)**: มีการละเมิด schema ของ Pandera ที่หลุดเข้าสู่คลังฟีเจอร์หรือคลังคำทำนายเท่ากับ **`0`** ครั้ง
  - **ความปลอดภัยของโควตา API (API Quota Safety)**: การใช้งาน Open-Meteo ในสภาวะปกติต้องต่ำกว่า **`< 20%`** ของเพดานฟรี `10,000` weighted calls/day อย่างเคร่งครัด (`0.96%` สำหรับ 2 จังหวัด; `2.40%` สำหรับ 5 จังหวัด; **`3.36%`** สำหรับ **7 จังหวัดที่เปิดใช้งานจริง**)
  - **เกณฑ์คุณค่าของโมเดลพยากรณ์ (Forecast Value Gate)**: โมเดลที่นำไปใช้งานจริงต้องทำผลงานดีกว่า **Persistence**, **24h Seasonal Naive**, และ **Open-Meteo raw CAMS Global** ($SS_{\text{CAMS}} > 0$) ในภาพรวม โดยไม่ลดทอนความแม่นยำในช่วงเหตุการณ์ฝุ่นอันตราย (`PM2.5 > 37.5 µg/m³` และ `> 55.4 µg/m³`)
- **การรับประกันการใช้งานฟรีและโอเพนซอร์ส (Free-Access & Open-Source Guarantee)**:
  - **ข้อมูลเปิดและเข้าถึงฟรี 100% (ไม่ต้องใช้บัตรเครดิต)**: แหล่งข้อมูลสดและย้อนหลังใช้ **Open-Meteo APIs** แบบไม่ต้องใช้คีย์ (`FREE_API_NO_CC`, CC BY 4.0 ไม่แสวงหากำไร), **Air4Thai PCD Thailand** (`OPEN_DATA`, ไม่ต้องใช้คีย์ สำหรับค่าเป้าหมายจากสถานีจริง), **OpenAQ AWS Open Data Archive** (`OPEN_DATA`, `--no-sign-request`) / **OpenAQ API v3** (`FREE_API_NO_CC`, สมัครคีย์ฟรีด้วยอีเมล), **NASA FIRMS** (`OPEN_DATA`, ฟีดสด 7 วันไม่ต้องใช้คีย์ / `MAP_KEY` ฟรีสำหรับดึงย้อนหลัง) และไลบรารีออฟไลน์ **`python-holidays`** (`OPEN_DATA`, `MIT`)
  - **เอกสารวิชาการแบบ Open-Access 100%**: ตำราพื้นฐาน งานวิจัย และคู่มือวิศวกรรมทุกฉบับสามารถอ่านได้ฟรีทั้งหมด (`OPEN_ACCESS`: FPP3, Google Rules of ML, Google Cloud MLOps, NeurIPS/arXiv/PMC/เอกสารทางการ โดยไม่มีลิงก์ติด Paywall)
  - **สแตกแกนหลักแบบ Permissive OSI 100% + การติดตั้งแบบ Local-First / Zero-CC (สอดคล้องนโยบายปี 2026)**: รันบนเครื่อง Local ด้วย CPU ผ่าน Python + Docker Compose พร้อมระบบรันพยากรณ์รายชั่วโมง เทรนโมเดลรายสัปดาห์ และ CI/CT บน **GitHub Actions**, จัดเก็บประวัติ Parquet รายเดือนและโมเดลแชมเปียนแบบไร้ pickle บน **Hugging Face Dataset & Model Hub** และโฮสต์แดชบอร์ดสาธารณะฟรีไม่ใช้บัตรเครดิตบน **Streamlit Community Cloud** (แดชบอร์ดสองภาษา 5 แท็บแบบโต้ตอบได้) ร่วมกับ **GitHub Pages และ Hugging Face Spaces (`SDK: Static`)** *(หมายเหตุ: HF `SDK: Docker` Spaces เปลี่ยนเป็นแพ็กเกจ PRO ในปี 2026 จึงคง `docker/Dockerfile.space` ไว้สำหรับรัน Docker เองหรือบัญชี PRO)* ไลบรารีแกนหลักทั้งหมดใช้สัญญาอนุญาตแบบ Permissive OSI (`MIT`, `BSD-3-Clause`, `Apache-2.0`) ส่วน **`Grafana`** (`AGPL-3.0-only`) ซึ่งเป็นตัวเลือกเสริมสำหรับเครื่อง Local เท่านั้น ถูกแยกไว้อย่างชัดเจนในโปรไฟล์ Docker Compose เสริม

---

## 2. พจนานุกรมข้อมูลและพิมพ์เขียวการนำเข้าข้อมูล (Data Dictionary & Ingestion Blueprint)

### 2.1 ตารางแหล่งข้อมูลที่ผ่านการตรวจสอบและความสอดคล้องด้านสัญญาอนุญาต

| บทบาท | แหล่งข้อมูล / Endpoint | รอบการอัปเดตและข้อเท็จจริงเชิงพื้นที่ | การเข้าถึงและสัญญาอนุญาต | การยืนยันตัวตนและข้อจำกัดอัตรา (Rate Limit) |
| :--- | :--- | :--- | :--- | :--- |
| **ข้อมูลคุณภาพอากาศหลัก (สด + ย้อนหลัง)** | [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (`https://air-quality-api.open-meteo.com/v1/air-quality`, `domains=cams_global` / `auto`) | อัปเดตทุก **12 ชม.** (`00:00`/`12:00 UTC`); ข้อมูลต้นฉบับเป็น CAMS Global ราย **3 ชม.** ความละเอียด **`0.4°` (~45 กม.)** แล้วทำการ interpolate เป็นรายชั่วโมง; มีคลังย้อนหลังตั้งแต่ **ส.ค. 2022**; `past_days` สูงสุด 92 วัน; พยากรณ์ล่วงหน้า 5 วัน | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | ไม่ต้องใช้คีย์; ใช้โควตาร่วม **10,000 weighted calls/day**, 5,000/hr, 600/min |
| **ตัวแปรสภาพอากาศหลักแบบสด (Live Covariate)** | [Open-Meteo Weather Forecast API](https://open-meteo.com/en/docs) (`https://api.open-meteo.com/v1/forecast`) | รันแบบจำลองพยากรณ์อากาศเชิงตัวเลข (NWP) ต่อเนื่องรายชั่วโมง; `past_days` สูงสุด 92 วัน, `forecast_days` สูงสุด 16 วัน | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | ไม่ต้องใช้คีย์; ใช้โควตาฟรี Open-Meteo ร่วมกัน |
| **ข้อมูลสภาพอากาศย้อนหลังแบบไร้ Skew สำหรับเทรน** | [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) (`https://historical-forecast-api.open-meteo.com/v1/forecast`) | คลังข้อมูลพยากรณ์ NWP จริงที่เคยออกในอดีตรายชั่วโมงตั้งแต่ **~2021–2022** (มีลักษณะความคลาดเคลื่อนตรงกับพยากรณ์สดตอน Serving) | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | ไม่ต้องใช้คีย์; ใช้โควตาฟรี Open-Meteo ร่วมกัน |
| **ข้อมูลสภาพอากาศย้อนหลังอ้างอิง (เพื่อวินิจฉัยเท่านั้น)** | [Open-Meteo Historical Weather / Archive API](https://open-meteo.com/en/docs/historical-weather-api) (`https://archive-api.open-meteo.com/v1/archive`, ERA5 `0.25°` / ERA5-Land `0.1°`) | ข้อมูล Reanalysis รายชั่วโมงตั้งแต่ปี 1940; **มีความหน่วงขั้นต่ำ ~5 วัน** และใช้เวลาสูงสุด **~2 เดือน** สำหรับการปรับปรุงคุณภาพสมบูรณ์ของ ECMWF | `FREE_API_NO_CC (CC BY 4.0, non-commercial)` | ไม่ต้องใช้คีย์; ใช้โควตาฟรี Open-Meteo ร่วมกัน |
| **ข้อมูลปฏิทินวันหยุด (ออฟไลน์)** | [`python-holidays`](https://github.com/vacanza/python-holidays) (`holidays.country_holidays("TH")`) | แพ็กเกจ Python ออฟไลน์แบบระบุเวอร์ชัน รองรับวันหยุดทางจันทรคติ-สุริยคติของไทยและวันหยุดราชการ | `OPEN_DATA (MIT License)` | ไม่ต้องยืนยันตัวตน (ออฟไลน์ 100%, ไม่มีการเรียกเครือข่าย) |
| **ทางเลือก L3: ข้อมูลสถานีวัดจริงแบบสด** | [OpenAQ API v3](https://docs.openaq.org/) (`https://api.openaq.org/v3/`, สถานีกรมควบคุมมลพิษ / Air4Thai) | ข้อมูลตรวจวัดรายชั่วโมงตามสถานี; REST pagination ถูกจำกัดสูงสุดที่ `limit=1000` แถว/หน้า | `FREE_API_NO_CC (Provider Open Data; PCD / OpenAQ attribution)` | ลงทะเบียนอีเมลฟรีที่ [OpenAQ Explorer](https://explore.openaq.org/register); ต้องส่ง Header `X-API-Key` (v1/v2 ยกเลิกแล้ว); **60 req/min, 2,000 req/hr** |
| **ทางเลือก L3: ข้อมูลสถานีวัดจริงย้อนหลังแบบ Bulk** | [OpenAQ AWS Open Data Archive](https://registry.opendata.aws/openaq/) (`s3://openaq-data-archive/records/csv.gz/locationid={id}/year={year}/`) | พาร์ติชันไฟล์ `.csv.gz` รายวัน (ข้ามข้อจำกัด pagination ของ v3 REST) | `OPEN_DATA (Provider Open Data / AWS Open Data Registry)` | ไม่ต้องใช้คีย์ (`--no-sign-request`, ไม่ต้องมีบัญชี AWS) |
| **ทางเลือก L3: ข้อมูลตรงจากกรมควบคุมมลพิษ (PCD)** | [Air4Thai PCD Thailand](http://air4thai.pcd.go.th/services/getNewAQI_JSON.php) | ภาพรวมรายชั่วโมงของ **ค่าตรวจวัดปัจจุบันเท่านั้น** (ไม่มีพารามิเตอร์ดึงย้อนหลัง) | `OPEN_DATA (Thai Government Open Data; PCD attribution)` | ไม่ต้องใช้คีย์; ควรดึงอย่างสุภาพรายชั่วโมง; แทนค่ามลพิษที่ขาดหายด้วยตัวเลข **`-1`** (ต้องแปลง `-1 -> NaN` ใน Pandera); ระวังปัญหาสายโซ่ใบรับรอง TLS ใน Container ขนาดเล็ก |

#### แหล่งข้อมูลที่ตรวจสอบแล้วและคัดออก (Rejected Sources)
- **WAQI / AQICN (`https://api.waqi.info/`) — คัดออก**: แม้จะมี Token ฟรีผ่านอีเมล (~1,000 req/min) แต่เงื่อนไขการให้บริการ (Terms of Service) ห้ามการทำ bulk caching, การเก็บถาวร (archiving) หรือการเผยแพร่ซ้ำโดยไม่ได้รับอนุญาตเป็นลายลักษณ์อักษรอย่างเคร่งครัด และไม่มีบริการ REST backfill ย้อนหลังแบบเปิดในระดับฟรี
- **Nager.Date (`https://date.nager.at/api/v3/`) — คัดออก**: ประเทศไทย (`TH`) มีอยู่เพียงในรูป enum stub (`CountryCode.cs`) และคืนข้อความ *"No public holidays for Thailand available"* เนื่องจากข้อจำกัดการคำนวณปฏิทินจันทรคติ-สุริยคติของไทย การใช้ `python-holidays` (`MIT`) แบบออฟไลน์ช่วยขจัดทั้งความเสี่ยงปฏิทินว่างเปล่าและการพึ่งพา API ภายนอก

### 2.2 พิกัดจังหวัดเป้าหมายและโครงสร้างฟีเจอร์หลัก (Schema)

- **Level 1 (จังหวัดเดียวเพื่อเริ่มระบบ)**: **กรุงเทพฯ** (`13.7563°N, 100.5018°E`)
- **Level 2 (คู่จังหวัดหลัก — 2 จังหวัด)**: **กรุงเทพฯ** + **เชียงใหม่** (`18.7883°N, 98.9853°E`)
- **Level 3 (ชุดจังหวัดที่เปิดใช้งานจริง — 7 จังหวัดใน `configs/cities.yaml`)**: **กรุงเทพฯ**, **เชียงใหม่**, **เชียงราย** (`19.9105°N, 99.8406°E`), **น่าน** (`18.7756°N, 100.7730°E`), **ขอนแก่น** (`16.4322°N, 102.8236°E`), **หาดใหญ่** (`7.0086°N, 100.4747°E`), **ระยอง** (`12.6814°N, 101.2816°E`)

| กลุ่มตัวแปร | ชื่อคอลัมน์ / ตัวแปรที่ใช้จริง | หน่วยและข้อกำหนดความถูกต้อง (Pandera Contract) |
| :--- | :--- | :--- |
| **คีย์ตรวจสอบแหล่งที่มา (Lineage Keys)** | `city_id`, `timestamp_utc`, `forecast_issue_time_utc`, `target_time_utc`, `horizon_h` | มาตรฐาน UTC ISO-8601 อย่างเคร่งครัด (`timezone=UTC` ในพารามิเตอร์ API); `horizon_h in {6, 24}`; คีย์หลักแบบผสม `(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)` |
| **คุณภาพอากาศ (9 ตัวแปร, `<= 10` เกณฑ์น้ำหนักพื้นฐาน)** | `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `ozone`, `us_aqi`, `european_aqi`, `aerosol_optical_depth`, `dust` | `pm2_5 >= 0`, `pm10 >= 0`, ค่ามลพิษ/ละอองลอยต้องไม่ติดลบ; มีตัวตรวจอัตราค่าว่างต่อแบตช์; CAMS `pm2_5` ใช้เป็นฟีเจอร์และตัวอ้างอิง `SS_CAMS` (ส่วนค่ามัธยฐานสถานีจริงคือเป้าหมาย `y` ตาม ADR-4) |
| **อุตุนิยมวิทยา (7 ตัวแปร, `<= 10` เกณฑ์น้ำหนักพื้นฐาน)** | `temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `boundary_layer_height`, `surface_pressure` | `0 <= relative_humidity_2m <= 100`, `precipitation >= 0`, `wind_speed_10m >= 0`, `0 <= wind_direction_10m <= 360`, `boundary_layer_height >= 0` (ตรวจสอบแล้วว่ามีให้ดึงใน Additional Variables ครบทั้ง Forecast, Historical Forecast และ ERA5 Archive) |
| **ปฏิทินและฟีเจอร์คำนวณเพิ่ม (Derived Features)** | `is_th_holiday`, `hour_bkk_sin/cos`, `dow_bkk_sin/cos`, `doy_sin/cos`, `pm2_5_lag_{1,3,6,24,48,168}h`, `pm2_5_roll_mean_24h`, `wind_u`, `wind_v`, `cams_pm2_5_forecast` | คำนวณจากข้อมูล ณ เวลา `<= forecast_issue_time_utc` เท่านั้น (สำหรับ lag) และพยากรณ์อากาศ/CAMS สำหรับชั่วโมงเป้าหมายที่ออก ณ `<= forecast_issue_time_utc` (ปราศจากการรั่วไหลของข้อมูลอนาคต 100%) |

### 2.3 กลยุทธ์การดึงข้อมูลแบบสด (Live Polling) เทียบกับการดึงย้อนหลัง (Historical Backfill)

1. **การดึงข้อมูลสดรายชั่วโมง (Production Loop)**:
   - เรียก `air-quality-api.open-meteo.com/v1/air-quality` (`7` ตัวแปร AQ) และ `api.open-meteo.com/v1/forecast` (`7` ตัวแปรอากาศ) ด้วยพารามิเตอร์ `past_days=2&forecast_days=2&timezone=UTC` (ช่วงเวลา `4` วัน `<= 14`, ตัวแปร `7` ตัว `<= 10` $\rightarrow$ คิดเป็น **`1.0` weighted call/จังหวัด/endpoint** พอดี)
   - ห้ามเรียกใช้ ERA5 (`archive-api`) เพื่อดึงค่าจริงช่วง 0–5 วันล่าสุดเด็ดขาด เนื่องจากมีความหน่วงในการเผยแพร่ขั้นต่ำ ~5 วัน (และสูงสุด ~2 เดือนสำหรับการปรับแก้สมบูรณ์)
   - จัดเก็บทั้งคำพยากรณ์ล่วงหน้า `+6h`/`+24h` ที่เพิ่งสร้าง และค่าจริงรายชั่วโมงย้อนหลัง `past_days=2` ของ `pm2_5` เพื่อจับคู่ปรับเทียบคำทำนายในอดีตโดยอัตโนมัติผ่านคำสั่ง `UPSERT` แบบ idempotent ใน DuckDB
2. **การดึงข้อมูลย้อนหลัง 2 ปีแบบครั้งเดียว (`730` วัน)**:
   - ดึงข้อมูลย้อนหลัง **3 สตรีมของ Open-Meteo** ครอบคลุม `730` วัน (อยู่ในขอบเขตข้อมูลของ CAMS Global ตั้งแต่ ส.ค. 2022+ และ Historical Forecast ตั้งแต่ 2021+): (a) **Air Quality API**, (b) **Historical Forecast API** (ตัวแปรอากาศหลักแบบไร้ skew สำหรับเทรนโมเดล), และ (c) **ERA5 Archive API** (ใช้เฉพาะการทดลองเปรียบเทียบ skew แบบออฟไลน์เท่านั้น)
   - แบ่งช่วงดึงข้อมูลต่อจังหวัดและต่อสตรีมออกเป็น **8 ชุดรายไตรมาส** (`6 × 91` + `2 × 92` วัน = `730` วัน) เพื่อให้ทุกชุดมีจำนวนวันเกิน `14` วัน (ไม่โดนปัดเศษน้ำหนักขั้นต่ำ) และหลีกเลี่ยง HTTP timeout
   - บังคับใช้ **การหน่วงเวลาสุภาพที่ `1 req/s`** (`time.sleep(1.0)` พร้อม exponential backoff เมื่อพบ HTTP 429/5xx) แล้วบันทึกลงไฟล์ Parquet แบบแบ่งพาร์ติชัน + DuckDB เพื่อให้ทำ backfill เพียงครั้งเดียว
   - สำหรับทางเลือกข้อมูลสถานีวัดจริงย้อนหลังใน Level 3 ให้ข้ามข้อจำกัด REST ของ OpenAQ v3 (`limit=1000`) ไปดึงไฟล์ `.csv.gz` รายวันโดยตรงจาก `s3://openaq-data-archive/` ผ่าน `--no-sign-request` และปฏิบัติตาม Header `x-ratelimit-used` และ `x-ratelimit-reset` เมื่อเรียก OpenAQ v3 แบบสด
3. **ข้อเท็จจริงของข้อมูล CAMS `0.4°` (3 ชม. ต้นฉบับ / อัปเดตทุก 12 ชม.)**:
   - Open-Meteo ทำการ interpolate ข้อมูล CAMS Global ความละเอียด `~45 กม.` ราย 3 ชม. ซึ่งอัปเดตรอบใหม่ทุก `00:00` และ `12:00 UTC` ให้กลายเป็นข้อมูลรายชั่วโมงที่เรียบเนียน โครงสร้างนี้จับภาพปรากฏการณ์อุณหภูมิผกผันระดับภูมิภาคและการชะล้างจากฝนได้ดีเยี่ยมสำหรับไปป์ไลน์ Level 1–2 แต่จะลดทอนค่าพีคระดับถนนเฉพาะจุดและก่อให้เกิดรอยต่อขั้นบันไดเล็กน้อยทุก `00:00`/`12:00 UTC` (ซึ่งตรวจสอบไว้ใน Golden Event #8 และปรับเทียบเพิ่มเติมได้ด้วย OpenAQ/Air4Thai ใน Level 3)

### 2.4 งบประมาณโควตาที่ตรวจสอบด้วยโค้ดแล้ว (`../research/quota_check.py`)

Open-Meteo คำนวณน้ำหนักการเรียก API เทียบกับเพดานฟรี (`10,000/day`, `5,000/hr`, `600/min`, `310,000/เดือน 31 วัน`) ด้วยสูตร:

$$\text{weight} = n_{\text{locations}} \times \max\left(1.0, \frac{n_{\text{days}}}{14}\right) \times \max\left(1.0, \frac{n_{\text{variables}}}{10}\right) \times n_{\text{models}}$$

ตัวเลขทั้งหมดด้านล่างได้รับการยืนยันเชิงโปรแกรมผ่าน [`../research/quota_check.py`](../research/quota_check.py) (exit code `0`):

| รูปแบบการใช้งาน (Workload Scenario) | Weighted Calls / จำนวน HTTP Requests | สัดส่วนต่อเพดานฟรี (%) | การตรวจสอบพื้นที่จัดเก็บ / ความปลอดภัย |
| :--- | :--- | :--- | :--- |
| **การดึงข้อมูลสดรายชั่วโมง (2 จังหวัดหลัก: กรุงเทพฯ + เชียงใหม่)** | `4.0`/hr, **`96`/day**, **`2,976`/เดือน 31 วัน** | **`0.96%`** รายวันและรายเดือน (ผ่านเกณฑ์ `< 20%`) | ปลอดภัยมากภายใต้เพดาน `5,000/hr` และ `10,000/day` |
| **การดึงข้อมูลสดรายชั่วโมง (5 จังหวัด: + ขอนแก่น, หาดใหญ่, ระยอง)** | `10.0`/hr, **`240`/day**, **`7,440`/เดือน 31 วัน** | **`2.40%`** รายวันและรายเดือน (ผ่านเกณฑ์ `< 20%`) | ขยายจังหวัดได้สะอาดไร้ความเสี่ยงโควตาเต็ม |
| **การดึงข้อมูลสดรายชั่วโมง (7 จังหวัดที่เปิดใช้งานจริงใน `configs/cities.yaml`)** | `14.0`/hr, **`336`/day**, **`10,416`/เดือน 31 วัน** | **`3.36%`** รายวันและรายเดือน (ผ่านเกณฑ์ `< 20%`) | ยืนยันด้วย `research/quota_check.py`; เมื่อรวม backfill ครั้งเดียวของ 5 จังหวัดใหม่ (`782` weighted calls) ยังต่ำกว่า `< 50%` ของเพดานรายวัน |
| **ทางเลือก L3: OpenAQ v3 แบบสด (4 สถานี PCD)** | `4` req/hr (2 สถานี/จังหวัด) | **`0.20%`** ของเพดาน `2,000 req/hr` | เหลือพื้นที่รองรับ >99% |
| **Backfill ย้อนหลัง 2 ปี (2 จังหวัด, 730 วัน × 3 สตรีม, 8 ชุดรายไตรมาส)** | **`312.86`** weighted calls (**`48`** HTTP reqs); **`408.86`** เมื่อรวมการดึงสดในวันเดียวกัน | **`4.09%`** ของเพดานรายวัน | **`35,040`** แถว (`17,520`/จังหวัด), `~1.15 MB` Parquet, `~12.03 MB` DuckDB |
| **Backfill ย้อนหลัง 2 ปี (5 จังหวัด, 730 วัน × 3 สตรีม, 8 ชุดรายไตรมาส)** | **`782.14`** weighted calls (**`120`** HTTP reqs); **`1,022.14`** เมื่อรวมการดึงสดในวันเดียวกัน | **`10.22%`** ของเพดานรายวัน | **`87,600`** แถว, `~2.86 MB` Parquet, `~30.08 MB` DuckDB |
| **การตรวจสอบ Burst รายนาที (Backfill 5 จังหวัด)** | ถ้ายิงรวดเดียว `<1 นาที` = `782.14 > 600/min` (เกินเพดาน); **หน่วง `1 req/s`** = **`394.29`/min** (`60 × 92/14`) | **`65.7%`** ของเพดาน `600/min` (ปลอดภัย) | **บังคับใช้การหน่วง `1 req/s` สำหรับ Backfill** |
| **กับดักลูปถี่แบบไร้การควบคุม (`1 req/s` ชุดข้อมูลสด 2 จังหวัด)** | `4.0` weighted calls/sec | หมดเพดาน `5,000/hr` ใน **`20.8 นาที`**, หมดเพดาน `10,000/day` ใน **`41.7 นาที`** (แม้เพียง 1 จังหวัดที่ 1 req/s ก็หมดโควตารายวันใน **`2.78 ชม.`**) | พิสูจน์เหตุผลที่ต้องใช้ cron รายชั่วโมงและแคชใน DuckDB |

---

## 3. ตารางคัดเลือกเครื่องมือจาก Baseline สู่ SOTA (Baseline-to-SOTA Selection Matrix)

### 3.1 สแตกโอเพนซอร์ส OSI ที่ยังพัฒนาต่อเนื่องซึ่งได้รับการคัดเลือก

| ขั้นตอน (Stage) | วิธีการ / เครื่องมือ OSS ที่เลือก | สัญญาอนุญาตและสถานะ | เหตุผลที่คัดเลือกและเอกสารอ้างอิงรองรับ |
| :--- | :--- | :--- | :--- |
| **Zero-ML Baselines** | Persistence ($y_{t+h}=y_t$), 24h Seasonal Naive ($y_{t+h-24}$), และพยากรณ์ดิบ Open-Meteo raw CAMS Global `pm2_5` | N/A (`OPEN_ACCESS` จาก [FPP3](https://otexts.com/fpp3/)) | เกณฑ์ขั้นต่ำบังคับของ Level 1: แยกแยะความนิ่งตามรอบวันและพิสูจน์ว่าโมเดล ML เอาชนะแบบจำลองฟิสิกส์บรรยากาศต้นทางได้จริงก่อนขึ้นระบบ |
| **Linear Sanity Baseline** | [`scikit-learn`](https://github.com/scikit-learn/scikit-learn) (`Ridge` / `ElasticNet`, `TimeSeriesSplit`, `Pipeline`) | `OSS (BSD-3-Clause)` / `ACTIVE` | โมเดลเชิงเส้นรันบน CPU <2 วินาที (ตาม [Zeng et al., arXiv:2205.13504](https://arxiv.org/abs/2205.13504) และ [Google Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)); การรวมขั้นตอนเตรียมฟีเจอร์ไว้ใน `Pipeline` ช่วยกำจัด feature skew |
| **Statistical Benchmark** | [`Nixtla/statsforecast`](https://github.com/Nixtla/statsforecast) (`SeasonalNaive`, `MSTL`, `AutoETS`) | `OSS (Apache-2.0)` / `ACTIVE` | เครื่องมือเปรียบเทียบเชิงสถิติและแยกองค์ประกอบอนุกรมเวลาหลายจังหวัดบน CPU ที่รวดเร็ว ทดแทนไลบรารีฐาน Stan ที่หนักเครื่อง |
| **โมเดลหลักสำหรับ Production (Level 1–2)** | [`LightGBM`](https://github.com/microsoft/LightGBM) (direct multi-horizon และ CAMS-residual $\Delta_{t+h}$ regressor; เสริมด้วย [`skforecast`](https://github.com/skforecast/skforecast) ได้) | `OSS (MIT)` / `ACTIVE` (`skforecast`: `BSD-3-Clause`) | เทรนซ้ำบน CPU ใช้เวลา 5–30 วินาที, ไฟล์โมเดล `<5 MB`, จับปฏิกิริยาแบบไม่เชิงเส้นระหว่างสภาพอากาศและมลพิษได้ดี (`wind_speed_10m` × `boundary_layer_height` × `precipitation`) อ้างอิง [Ke et al. (NeurIPS 2017)](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf), [Elsayed et al. (arXiv:2101.02118)](https://arxiv.org/abs/2101.02118) และ [Zhong et al. (PMC8566180)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8566180/) |
| **การจัดเก็บและตรวจสอบความถูกต้องของข้อมูล** | [`DuckDB`](https://github.com/duckdb/duckdb) + [`Pandera`](https://github.com/unionai-oss/pandera) + `pandas` / `httpx` | `OSS (MIT)` / `ACTIVE` (`pandas`/`httpx`: `BSD-3-Clause`) | ฐานข้อมูล OLAP SQL/Parquet แบบฝังตัวไม่ต้องตั้งเซิร์ฟเวอร์ ([DuckDB Docs](https://duckdb.org/docs/)) คู่กับการตรวจ schema DataFrame ที่กระชับและผสานกับ `pytest` ได้สะอาด (เลือกแทน `Great Expectations` เพื่อหลีกเลี่ยงภาระไฟล์ตั้งค่า Data Context ที่ซับซ้อนเกินไปสำหรับระดับ `05-06/10`) |
| **การติดตามการทดลองและทะเบียนโมเดล** | [`MLflow`](https://github.com/mlflow/mlflow) (Tracking + Model Registry aliases `Champion`/`Challenger`) | `OSS (Apache-2.0)` / `ACTIVE` | มาตรฐานการบันทึกพารามิเตอร์ ตัวชี้วัด อาร์ติแฟกต์ การตรวจสอบย้อนกลับ และการเลื่อนขั้น/ย้อนกลับโมเดลด้วย alias ([MLflow Docs](https://mlflow.org/docs/latest/model-registry.html)) |
| **การให้บริการและการบรรจุ Container** | [`FastAPI`](https://github.com/fastapi/fastapi) + `Uvicorn` + Docker / Docker Compose + `pytest` | `OSS (MIT)` / `ACTIVE` (`Uvicorn`: `BSD-3-Clause`) | REST API ภาษา Python ที่เบาและมีการตรวจชนิดข้อมูลด้วย Pydantic (`/predict`, `/health`, `/metrics`) ตาม [FastAPI Docker Guide](https://fastapi.tiangolo.com/deployment/docker/) |
| **การเฝ้าระวังและแดชบอร์ดสาธารณะ** | [`Evidently`](https://github.com/evidentlyai/evidently) + [`Streamlit`](https://github.com/streamlit/streamlit) | `OSS (Apache-2.0)` / `ACTIVE` | สร้างรายงาน HTML `DataDriftPreset` / `RegressionPreset` อัตโนมัติฝังตรงเข้าสู่ UI สาธารณะแบบสดของ Streamlit บน [Hugging Face Spaces (Docker SDK)](https://huggingface.co/docs/hub/spaces-sdks-docker) ฟรีไม่ใช้บัตรเครดิต |
| **Level 3: ความไม่แน่นอนและข้อมูลสตรีมมิ่ง** | Conformal Intervals (`EnbPI` [arXiv:2010.09107](https://arxiv.org/abs/2010.09107) / `ACI` [arXiv:2106.00170](https://arxiv.org/abs/2106.00170)) และ [`online-ml/river`](https://github.com/online-ml/river) (`ADWIN`, `PageHinkley`) | `OPEN_ACCESS` / `OSS (BSD-3-Clause)` / `ACTIVE` | สร้างช่วงความเชื่อมั่น 80%/90% แบบไม่ต้องสมมติการแจกแจงภายใต้สภาวะ distribution shift โดยไม่เพิ่มภาระเทรนซ้ำ; `River` คือผู้สืบทอด OSI ที่ยังมีชีวิตของ `scikit-multiflow` |
| **Level 3: ทางเลือกเปรียบเทียบ Deep Learning** | `TFT` ([arXiv:1912.09363](https://arxiv.org/abs/1912.09363)), `PatchTST` ([arXiv:2211.14730](https://arxiv.org/abs/2211.14730)), `Chronos` ([arXiv:2403.07815](https://arxiv.org/abs/2403.07815)) | `OPEN_ACCESS` | ใช้เปรียบเทียบ *หลังจาก* ระบบ CT และ drift ops ของ Level 3 เสถียรแล้วเท่านั้น เนื่องจากอิมเมจขนาดใหญ่ระดับ GPU (>2 GB) และข้อจำกัดแบบตัวแปรเดี่ยว (`PatchTST`/`Chronos` ไม่รับพยากรณ์ฝน/ลมแบบสด) ทำให้ไม่เหมาะกับ Production ใน Level 1–2 |
| **ทางเลือกเสริม: Telemetry เฉพาะบนเครื่อง Local** | [`Prometheus`](https://github.com/prometheus/prometheus) (`prometheus-client`) + ทางเลือก [`Grafana`](https://github.com/grafana/grafana) | `Prometheus`: `OSS (Apache-2.0)` / `ACTIVE`; **`Grafana`: `OSS (AGPL-3.0-only)`** / `ACTIVE` | **ขอบเขตสัญญาอนุญาต:** Grafana เปลี่ยนจาก `Apache-2.0` เป็น **`AGPL-3.0-only`** ตั้งแต่ v8.0 จึงต้องรักษาแกนระบบสาธารณะให้เป็น Permissive 100% (`Streamlit` + `Evidently` + `Prometheus`) และแยก `Grafana` ไว้เฉพาะในโปรไฟล์ `docker-compose.observability.yml` แบบ opt-in บนเครื่อง Local เท่านั้น |

### 3.2 บัญชีเฝ้าระวังเครื่องมือเก่าและไม่ใช่ OSI (คัดออกอย่างชัดเจน)

| เครื่องมือที่คัดออก | สัญญาอนุญาตและสถานะ | เหตุผลที่คัดออกและเครื่องมือทดแทนที่ใช้งานจริง |
| :--- | :--- | :--- |
| [`SeldonIO/alibi-detect`](https://github.com/SeldonIO/alibi-detect) | `NON_OSI (BSL-1.1 since v0.11.5)` / Watchlist | เปลี่ยนสัญญาอนุญาตจาก `Apache-2.0` เป็น Business Source License 1.1 (source-available ไม่ใช่ OSI open source) **แทนที่ด้วย:** `evidentlyai/evidently` (`Apache-2.0`, `ACTIVE`) |
| [`scikit-multiflow`](https://github.com/scikit-multiflow/scikit-multiflow) | `OSS (BSD-3-Clause)` / `LEGACY_UNMAINTAINED` | ยุติการพัฒนาต่อเนื่องและควบรวมกับ `creme` เป็น `online-ml/river` **แทนที่ด้วย:** `evidentlyai/evidently` (`Apache-2.0`) สำหรับ drift แบบแบตช์/หน้าต่างเวลา และ `online-ml/river` (`BSD-3-Clause`) สำหรับสตรีมมิ่ง |
| [`facebook/prophet`](https://github.com/facebook/prophet) | `OSS (MIT)` / `MAINTENANCE_MODE` | อยู่ในโหมดบำรุงรักษาเท่านั้น เพิ่มขนาด Docker image จาก CmdStan/C++ อย่างมาก และรับมือการเปลี่ยนแปลงสภาพอากาศแบบไม่เชิงเส้นเฉียบพลันได้ไม่ดี **แทนที่ด้วย:** `LightGBM` (`MIT`) + `Nixtla/statsforecast` (`Apache-2.0`) |
| [`uber/orbit`](https://github.com/uber/orbit) | `OSS (Apache-2.0)` / `LEGACY_UNMAINTAINED` | ลดรอบการพัฒนาลงและใช้การสุ่มตัวอย่างแบบ Bayesian (Stan/Pyro) ที่ช้าเกินไปสำหรับรอบรันรายชั่วโมงบน CPU **แทนที่ด้วย:** `Nixtla/statsforecast` (`Apache-2.0`) + `LightGBM` (`MIT`) |

---

## 4. กับดักหลักเชิงระเบียบวิธีและโปรโตคอลการประเมินผล (Core Trap & Evaluation Protocol)

### 4.1 กับดักหลักเชิงระเบียบวิธี (ความล้มเหลวแบบคู่ขนาน)

อ้างอิงจาก [Sculley et al. (NeurIPS 2015)](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) และ [Lu et al. (arXiv:2004.05785)](https://arxiv.org/abs/2004.05785) ระบบ MLOps พยากรณ์ $\text{PM}_{2.5}$ รายชั่วโมงในประเทศไทยที่ออกแบบอย่างผิวเผินมักล้มเหลวแบบเงียบเชียบผ่าน **กลไกที่เชื่อมโยงกัน 2 ประการ**:

1. **ความคลาดเคลื่อนระหว่างการเทรนกับการให้บริการ (ERA5 Reanalysis vs. Live NWP Forecasts) และความเรียบเทียมของ CAMS**:
   - *Reanalysis vs. Forecast Skew*: การเทรนโมเดลด้วยข้อมูล **ERA5 reanalysis** ที่ผ่านการปรับแก้ย้อนหลังจนสะอาด (`archive-api`, หน่วง ~5 วันถึง 2 เดือน) แต่นำไปรันจริงกับข้อมูลพยากรณ์อากาศสดที่มีความคลาดเคลื่อน (`api.open-meteo.com/v1/forecast`) ทำให้โมเดลให้น้ำหนักมากเกินไปกับสัญญาณ `boundary_layer_height`, `wind_speed_10m` และ `precipitation` ซึ่งมีความคลาดเคลื่อนสะสมที่ระยะ `+24h` ช่วงเกิดพายุฝนฟ้าคะนองหรือการสลายตัวของชั้นอุณหภูมิผกผัน **วิธีรับมือ:** เทรนและตรวจสอบโมเดลด้วยข้อมูลพยากรณ์อากาศ NWP จริงในอดีตจาก **Open-Meteo Historical Forecast API** (`historical-forecast-api`) โดยเก็บ ERA5 ไว้เฉพาะการทดลองเปรียบเทียบ skew แบบออฟไลน์ใน Level 1 เท่านั้น
   - *ผลกระทบของ CAMS ราย 3 ชม. / อัปเดตทุก 12 ชม.*: เนื่องจาก Open-Meteo นำข้อมูล `cams_global` ความละเอียด `0.4°` (~45 กม.) ราย 3 ชม. ที่อัปเดตทุก `00:00`/`12:00 UTC` มา interpolate เป็นรายชั่วโมง โมเดล autoregressive lag แบบทั่วไปมัก overfit ความเรียบเนียนระหว่างชั่วโมง เข้าใจผิดว่ารอยต่อการอัปเดตทุก 12 ชม. เป็นเหตุการณ์ทางกายภาพ และพยากรณ์ค่าฝุ่นพีคต่ำเกินจริง เว้นแต่จะตั้งกรอบเป้าหมายเทียบกับ CAMS baseline (ด้วยเป้าหมายส่วนต่าง residual $\Delta_{t+h} = y_{t+h} - \hat{y}^{\text{CAMS}}_{t+h}$)
2. **การเปลี่ยนระบอบสภาพอากาศ (Meteorological Regime Shifts) เทียบกับการเสื่อมสภาพของโมเดลจริง**:
   - ประเทศไทยเกิดการเปลี่ยนสภาวะอากาศอย่างฉับพลันระหว่าง **ฤดูแล้งที่มีอุณหภูมิผกผันตอนกลางคืนและหมอกควันจากการเผาทางการเกษตร** (พ.ย.–เม.ย.: ชั้นบรรยากาศผสมตื้น ลมสงบ $\text{PM}_{2.5} > 75.1\ \mu\text{g/m}^3$) กับ **ฝนตกหนักชะล้างฝุ่น / มรสุมตะวันตกเฉียงใต้** (พ.ค.–ต.ค. รวมถึงพายุฤดูร้อนเดือนเมษายนที่ทำให้ $\text{PM}_{2.5}$ ลดลง `> 50%` ภายในไม่กี่ชั่วโมง) ซ้อนทับด้วย **ปริมาณจราจรที่ลดลงในช่วงวันหยุดยาว** (สงกรานต์, ปีใหม่)
   - *การแจ้งเตือน Drift ลวง (False Drift Alarms)*: การจับ covariate drift ดิบ (PSI / Wasserstein / KS บน `pm2_5`, `precipitation`, `boundary_layer_height`) จะส่งสัญญาณเตือนสีแดงตลอดเวลาทุกครั้งที่พายุฝนเข้าหรือฤดูฝุ่นเริ่มต้น แม้ว่าโมเดลจะพยากรณ์การเปลี่ยนแปลงตามสภาพอากาศนั้นได้อย่างแม่นยำก็ตาม ก่อให้เกิดภาวะเหนื่อยล้าจากการแจ้งเตือน (alert fatigue) และการสั่งเทรนโมเดลซ้ำแบบผิดจังหวะ
   - *ความบอดต่อช่วงค่าฝุ่นวิกฤต (Asymmetric Peak Blindness)*: การรายงานเฉพาะค่า MAE เฉลี่ยรายปีหรือค่าเฉลี่ยรวมทำให้โมเดลดูแม่นยำเพราะชั่วโมงหน้าฝนที่อากาศสะอาด (`5–15 µg/m³`) มีสัดส่วนสูง ทั้งที่พยากรณ์พลาดอย่างรุนแรงในช่วงฝุ่นอันตราย (`> 37.5 µg/m³` และ `> 55.4 µg/m³`)

### 4.2 เกณฑ์มาตรฐานเชิงปริมาณ โปรโตคอลการตรวจสอบ และเกณฑ์เลื่อนขั้นโมเดล

- **วินัยการแบ่งข้อมูลตรวจสอบ (Validation Discipline)**: ใช้ **expanding-window / rolling-origin time-series cross-validation** อย่างเคร่งครัด (ห้ามใช้ random k-fold เด็ดขาด) ทุกการเชื่อมตารางทั้งตอนเทรนและตอนรันจริงต้องทำ **point-in-time alignment** ตาม `forecast_issue_time_utc` และประเมินผลแยกสำหรับระยะ **`+6h`** กับ **`+24h`** รวมถึงแยกตามแต่ละจังหวัด
- **บันไดเปรียบเทียบ 4 ระดับบังคับ (Mandatory 4-Tier Benchmark Ladder)**:
  1. **Zero-ML Floor 1 — Persistence**: $\hat{y}_{t+h} = y_t$ (ด่านหินที่ระยะ `+6h` ในช่วงอากาศปิดลมนิ่ง)
  2. **Zero-ML Floor 2 — 24h Seasonal Naive**: $\hat{y}_{t+h} = y_{t+h-24}$ (แยกความสามารถด้านสภาพอากาศออกจากการจำวัฏจักรชั่วโมงเร่งด่วน/ชั้นบรรยากาศรายวัน)
  3. **Zero-ML Floor 3 — Open-Meteo Raw CAMS Global**: $\hat{y}_{t+h} = \hat{y}^{\text{CAMS}}_{t+h \mid t}$ (**ด่านตัดสินความคุ้มค่าในการนำ ML ขึ้น Production**)
  4. **Linear Sanity Baseline — Regularized `Ridge`**: โมเดลเชิงเส้น `scikit-learn` บนฟีเจอร์ lag + พยากรณ์อากาศ + เวลาแบบวงกลม + วันหยุด `python-holidays` (`TH`) (ยืนยันว่าความไม่เชิงเส้นของ `LightGBM` ให้ผลลัพธ์ดีขึ้นจริง)

| มิติการประเมิน | ตัวชี้วัด / สูตรคำนวณ | เกณฑ์ปฏิบัติการและเหตุผลรองรับ |
| :--- | :--- | :--- |
| **ความแม่นยำภาพรวม** | **MAE ($\mu\text{g/m}^3$)** และ **RMSE ($\mu\text{g/m}^3$)** รายชั่วโมงแยกตามจังหวัดและระยะเวลา (`+6h`, `+24h`) | ต้องชนะ Persistence, 24h Seasonal Naive และ raw CAMS Global ทั้งบน rolling-origin CV และหน้าต่างข้อมูลสด 7 วันล่าสุด |
| **ความปลอดภัยช่วงฝุ่นวิกฤต (Peak-Episode Safety)** | **Sliced MAE** และ **Threshold-Exceedance F1** ที่ **`PM2.5 > 37.5 µg/m³`** (ค่ามาตรฐานเฉลี่ย 24 ชม. ของกรมควบคุมมลพิษ / Thai AQI 100 มีผล มิ.ย. 2023) และ **`PM2.5 > 55.4 µg/m³`** (จุดเริ่มต้นระดับสีแดง "Unhealthy" ของ US EPA 2024 ที่ `>= 55.5 µg/m³`) | ป้องกันไม่ให้ชั่วโมงอากาศสะอาดในฤดูมรสุมกลบความผิดพลาดของการแจ้งเตือนฝุ่นอันตราย |
| **เกณฑ์ทักษะเทียบแบบจำลองฟิสิกส์** | $SS_{\text{CAMS}} = 1 - \dfrac{\text{MAE}_{\text{model}}}{\text{MAE}_{\text{CAMS}}}$ | การเลื่อนขั้นโมเดลต้องมี **`SS_CAMS > 0`** ในภาพรวม และไม่เสื่อมลงในช่วง `> 37.5 µg/m³` |
| **การสอบเทียบความไม่แน่นอน (L3)** | ค่า **80% / 90% Prediction-Interval Coverage** เชิงประจักษ์ และความกว้างเฉลี่ยของช่วง (`EnbPI` / `ACI`) | ตรวจสอบความน่าเชื่อถือของช่วงความเชื่อมั่นเมื่อเกิดฝุ่นพุ่งสูงเฉียบพลันหรือพายุฝนชะล้าง |
| **SLA ด้าน Serving และปฏิบัติการ** | `/predict` **`p95 < 250 ms`** บนเครื่อง Local (`< 500 ms` CPU ฟรี); Actions รายชั่วโมง **`< 3 min`** และความหน่วง **`<= 15 min`**; การละเมิด Pandera **`0`** ครั้ง; โควตา Open-Meteo **`< 20%`** ของเพดานรายวัน | รักษามาตรฐานระบบระดับ Production บนทรัพยากร CPU ฟรีโดยไม่เสี่ยงถูกบล็อก API |

### 4.3 เหตุการณ์อ้างอิงทองคำ (Golden Reference Events — 8 ช่วงเวลาตรวจสอบคัดสรร)

ทั้ง 8 เหตุการณ์อยู่ภายในช่วงคลังข้อมูลที่ตรวจสอบแล้วของ **Open-Meteo Air Quality (สิงหาคม 2022 – ปัจจุบัน)** โดยจับคู่ระหว่าง **เหตุการณ์ฝุ่นวิกฤตจริง (true positives)** และ **กรณีทดสอบหลอก / ตัวแปรกวน (hard negatives / confounders)**:

| # | เหตุการณ์อ้างอิง (Golden Reference Event) | จังหวัด / ขอบเขต | ช่วงวันที่ | พฤติกรรมจริงที่คาดหวังและเกณฑ์การผ่าน (Pass Criteria) |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **วิกฤตฝุ่นฉุกเฉินกรุงเทพฯ และสั่งปิด 352 โรงเรียน** | กรุงเทพฯ | `2025-01-20` ถึง `2025-01-31` (ปิดโรงเรียนสูงสุด 23–24 ม.ค.; รถสาธารณะฟรี 25–31 ม.ค.) | **True-Positive ฝุ่นวิกฤต + ปัจจัยนโยบาย:** ภาวะอุณหภูมิผกผันลมนิ่งยาวนานดัน $\text{PM}_{2.5} > 75.1\ \mu\text{g/m}^3$ ตามด้วยมาตรการขนส่งสาธารณะฟรี 7 วัน *เกณฑ์ผ่าน:* ชนะ CAMS/Persistence ด้าน peak MAE ที่ `+6h/+24h` และบันทึกการเปลี่ยนแปลงของ residual ช่วงมาตรการรถฟรีให้ผู้ดูแลระบบติดแท็กได้ |
| **2** | **พีคฤดูเผาประวัติศาสตร์อันดับ 1 ของโลกที่เชียงใหม่** | เชียงใหม่ | `2023-03-25` ถึง `2023-04-15` (อันดับ 1 ของโลก 30 มี.ค.–1 เม.ย.; ค่าเฉลี่ย เม.ย. `104.2 µg/m³`) | **True-Positive หมอกควันชีวมวลรุนแรง:** ควันไฟป่าและการเผาถูกกักในแอ่งหุบเขาระดับอันตรายยาวนานหลายสัปดาห์ขณะที่กรุงเทพฯ ต่ำกว่ามาก *เกณฑ์ผ่าน:* การตั้งเป้าหมายแบบ CAMS-residual ป้องกันปัญหาโมเดลต้นไม้ (GBDT) ตันที่ขอบบน และพิสูจน์การรองรับความต่างระหว่างเมือง |
| **3** | **เหตุการณ์อุณหภูมิผกผันและคำสั่ง WFH ของ กทม.** | กรุงเทพฯ | `2024-02-13` ถึง `2024-02-17` (คำสั่ง WFH กทม. 15–16 ก.พ.) | **True-Positive การก่อตัวรวดเร็ว:** ค่าฝุ่นพุ่งข้าม `37.5–55.4 µg/m³` อย่างรวดเร็วภายใต้ลมอ่อนและ `boundary_layer_height` ตื้น *เกณฑ์ผ่าน:* `LightGBM` ที่ใช้พยากรณ์อากาศคาดการณ์การพุ่งขึ้นได้ล่วงหน้ากว่า Persistence และ 24h Seasonal Naive ที่ตอบสนองช้า |
| **4** | **การกลับมาซ้ำของพีคฤดูเผาเชียงใหม่ข้ามปี** | เชียงใหม่ | `2024-03-10` ถึง `2024-03-20` (อันดับ 1 ของโลก 15 มี.ค. 2024) | **True-Positive การเกิดซ้ำข้ามปี (Out-of-Time):** หมอกควันภาคเหนือรุนแรงกลับมาเกิดซ้ำหลังช่วงเทรนปี 2023 หนึ่งปี *เกณฑ์ผ่าน:* แสดงความสามารถขยายผลข้ามปีได้ดีโดยไม่เข้าใจผิดว่าพีคตามฤดูกาลคือการเสื่อมของโมเดล |
| **5** | **จราจรลดลงช่วงสงกรานต์และพายุฤดูร้อนชะล้างฝุ่นรุนแรง** | กรุงเทพฯ และเชียงใหม่ | `2025-04-12` ถึง `2025-04-15` (ประกาศเตือนพายุฤดูร้อนกรมอุตุฯ 12–14 เม.ย.; สงกรานต์ 13–15 เม.ย.) | **Hard Negative / ตัวแปรกวนคู่:** การเดินทางออกต่างจังหวัดช่วงวันหยุด (`python-holidays` `TH`) เกิดพร้อมพายุฝนฟ้าคะนองชะล้าง $\text{PM}_{2.5}$ ดิ่งลงในไม่กี่ชั่วโมง *เกณฑ์ผ่าน:* ติดตามการลดลงได้แม่นยำผ่าน `precipitation`/`wind_speed_10m`/วันหยุด โดย **ไม่มีการสั่งเทรนซ้ำหลอก (0 false drift retrains)** |
| **6** | **หย่อมความกดอากาศต่ำพายุยางิและฝนตกหนักมรสุมตะวันตกเฉียงใต้** | เชียงใหม่ และกรุงเทพฯ | `2024-09-07` ถึง `2024-09-16` (ความชื้นพายุยางิและน้ำท่วมภาคเหนือ 8–12 ก.ย.) | **Hard Negative / การเปลี่ยนระบอบสภาพอากาศปกติ:** ฝนตกหนักทำให้เกิด covariate shift รุนแรงใน `precipitation`/`relative_humidity_2m` ขณะที่ $\text{PM}_{2.5} < 15\ \mu\text{g/m}^3$ *เกณฑ์ผ่าน:* Evidently แสดงเพียงป้ายแจ้งข้อมูล covariate shift; **residual หลังคุมสภาพอากาศยังคงต่ำ -> ไม่กระตุ้นการเทรนซ้ำอัตโนมัติ (0 triggers)** |
| **7** | **จราจรและโรงงานลดลงช่วงวันหยุดปีใหม่** | กรุงเทพฯ | `2024-12-31` ถึง `2025-01-02` | **Hard Negative / ตัวแปรกวนด้านปฏิทิน:** เกิดกลางฤดูแล้งที่สภาพอากาศเอื้อต่อการสะสมฝุ่นแต่การจราจรและอุตสาหกรรมหยุดชะงัก *เกณฑ์ผ่าน:* `python-holidays` (`TH`) แบบออฟไลน์ช่วยลดการพยากรณ์สูงเกินจริงในช่วงเช้าวันที่ 1 ม.ค. เมื่อเทียบกับ 24h Seasonal Naive |
| **8** | **รอยต่อการอัปเดตรอบพยากรณ์ทุก 12 ชม. ของ CAMS Global** | กรุงเทพฯ และเชียงใหม่ | เกิดประจำทุกวันเวลา `00:00 UTC` / `12:00 UTC` (ตรวจสอบช่วง `2025-01-22` ถึง `2025-01-25`) | **Hard Negative / ผลกระทบจากแหล่งข้อมูลต้นทาง:** เกิดการปรับขั้นบันไดเมื่อ Copernicus รีเฟรชรอบพยากรณ์ 3 ชม. ช่วงที่ฝุ่นเปลี่ยนแปลงชัน *เกณฑ์ผ่าน:* การเก็บ `forecast_issue_time_utc` + กฎ hysteresis ของการแจ้งเตือนป้องกัน false anomaly alerts ได้สมบูรณ์ |

---

## 5. สถาปัตยกรรมแบบก้าวหน้า (Progressive Architecture: Levels 1-3)

ยึดตาม [กรอบวุฒิภาวะ MLOps ของ Google Cloud](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) โดยแต่ละระดับจะส่งมอบระบบแนวตั้ง (vertical slice) ที่สมบูรณ์และผ่านการทดสอบก่อนเพิ่มขนาดหรือระบบอัตโนมัติแบบวงปิด

### 5.1 บันทึกการตัดสินใจด้านสถาปัตยกรรม (Architecture Decision Records — ADRs)

#### ADR-1 (Level 1 Thin Slice — ไปป์ไลน์สมบูรณ์แบบทำซ้ำได้บนเครื่อง Local สำหรับกรุงเทพฯ)
- **การตัดสินใจ (Decision)**: สร้างไปป์ไลน์ครบวงจรสำหรับจังหวัดเดียว (**กรุงเทพฯ**) ดึงข้อมูลย้อนหลัง 2 ปี (`730` วัน แบ่ง 8 ชุดรายไตรมาสต่อสตรีมที่ `1 req/s`) จาก **Open-Meteo Air Quality** + **Historical Forecast API** (รวมถึง ERA5 เฉพาะเพื่อทำสคริปต์/โน้ตบุ๊กเปรียบเทียบ skew แบบออฟไลน์) จัดเก็บข้อมูลที่ผ่านการตรวจสอบใน **DuckDB + Parquet** พร้อมสัญญาตรวจสอบ **Pandera**, เปรียบเทียบ **3 Zero-ML baselines + `Ridge` + `LightGBM`** (ประเมินระหว่างเป้าหมายตรง `pm2_5` กับ CAMS-residual $\Delta_{t+h}$) บน **MLflow Tracking** และให้บริการพยากรณ์ผ่าน **FastAPI + Uvicorn** ใน Docker (`POST /predict`, `GET /health`) ซึ่งตรวจสอบด้วย `pytest` และเหตุการณ์ทองคำของกรุงเทพฯ (#1, #3, #5, #7)
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: ตัดความซับซ้อนของการจัดการหลายจังหวัดออกไปในวันแรก แต่บังคับใช้วินัยระดับ Production ตั้งแต่ต้น (point-in-time joins, การ serialize `scikit-learn` Pipeline, การตรวจ schema และ Container) การเริ่มจาก 1 จังหวัดจะเลื่อนการเปรียบเทียบ global-vs-fleet model ไปยัง Level 2 แต่ช่วยพิสูจน์การแก้ skew และค่า $SS_{\text{CAMS}} > 0$ ได้อย่างรวดเร็วบน CPU

#### ADR-2 (Level 2 Scale, Storage & Zero-CC Live Observability Ops)
- **การตัดสินใจ (Decision)**: ขยายขอบเขตเป็น **กรุงเทพฯ + เชียงใหม่** (`96 weighted calls/day` = `0.96%` ของเพดาน) โดยตั้งค่าพิกัดจังหวัดผ่าน YAML เพื่อรองรับ **5 จังหวัด** (`240/day` = `2.40%` ของเพดาน) ทำการทดลองควบคุมใน MLflow เปรียบเทียบ **โมเดล `LightGBM` รวม 1 ตัวสำหรับหลายจังหวัด (global model)** (ใช้ฟิสิกส์สภาพอากาศร่วม + พิกัด/ระดับความสูง/รหัสเมือง) กับ **โมเดลแยกตามจังหวัด (per-city fleet)** (ตรวจวัดกับพีคฤดูเผาเชียงใหม่ใน Golden Events #2 & #4) ตั้งระบบพยากรณ์สดรายชั่วโมงอัตโนมัติบน **GitHub Actions** เขียนข้อมูลแบบ `UPSERT` idempotent ด้วยคีย์ `(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)` ลง Parquet/DuckDB และปรับเทียบค่าจริงย้อนหลังที่ `+6h`/`+24h` อัตโนมัติ เผยแพร่แดชบอร์ด **Streamlit** แสดง Prediction-vs-Actual และสถานะโควตาแบบสดบน **Hugging Face Spaces (Docker SDK, port `7860`)** แบบไม่ใช้บัตรเครดิต พร้อมบังคับใช้ **นโยบายลดการแจ้งเตือนซ้ำและ hysteresis ระดับเหตุการณ์** (cooldown `6 ชม.`, คงอยู่อย่างน้อย `2 ชม.` รอบเกณฑ์ `37.5`/`55.5 µg/m³` และรอยต่อ CAMS 12 ชม.) พร้อมจัดทำโปรไฟล์ `docker-compose.observability.yml` แบบ opt-in เฉพาะเครื่อง Local สำหรับ `Prometheus` (`Apache-2.0`) + `Grafana` (`AGPL-3.0-only`)
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: GitHub Actions + Hugging Face Spaces มอบระบบ Observability สาธารณะ 24/7 โดยไม่เสียค่าใช้จ่าย แต่เนื่องจากดิสก์ของ Space container เป็นแบบชั่วคราว (ephemeral) จึงต้องบันทึกไฟล์ Parquet แบบแบ่งพาร์ติชันและล็อกคำพยากรณ์ไปยัง Hugging Face Dataset repo ฟรี (อ่านไม่ต้องใช้คีย์ / เขียนด้วย token ฟรี) หรือ GitHub branch/artifact แบบระบุเวอร์ชัน เพื่อไม่ให้ประวัติ Pred-vs-Actual สูญหายเมื่อ container รีสตาร์ต

#### ADR-3 (Level 3 Closed-Loop Drift Observability, Uncertainty & Automated Retraining)
- **การตัดสินใจ (Decision)**: ฝังรายงาน HTML ของ **Evidently** (`DataDriftPreset` + `RegressionPreset`) ที่รันตามกำหนดเวลาลงในแท็บของ Streamlit โดยจับคู่ covariate drift ดิบ (PSI/Wasserstein บน `boundary_layer_height`, `precipitation`, `wind_speed_10m`, `pm2_5`) เข้ากับ **residual drift ที่แยกตามระบอบสภาพอากาศ** (`dry-stagnant`, `rain-washout`, `public-holiday` และแยกตามเมือง) บังคับใช้ **เงื่อนไขการเทรนซ้ำแบบสองชั้น (dual-gate retraining trigger)**: covariate drift ดิบเพียงอย่างเดียว (เช่น ฝนพายุยางิใน Golden Event #6) จะแสดงเป็น *ป้ายแจ้งเปลี่ยนระบอบสภาพอากาศเชิงข้อมูล* เท่านั้น ส่วนงาน **Continuous Training (CT)** บน GitHub Actions จะทำงานเฉพาะเมื่อ **ค่า MAE สดเฉลี่ย 7 วันสูงกว่า `1.25x` ของค่า baseline ตอนตรวจสอบ หรือค่า $SS_{\text{CAMS}} < 0$ ต่อเนื่องครบ `72` ชั่วโมง** (รวมถึงรอบรีเฟรชรายเดือนตามปกติ) ครอบคำทำนายของ `LightGBM` ด้วยช่วงความเชื่อมั่น **split conformal / `EnbPI` / `ACI`** ที่ระดับ 80%/90%, ตรวจสอบทุก `Challenger` ด้วย rolling-origin CV + **เหตุการณ์ทองคำครบทั้ง 8 เหตุการณ์**, และเลื่อนขั้นหรือย้อนกลับผ่าน alias ของ **MLflow Model Registry** (`Champion` / `Challenger`) พร้อมทางเลือกเสริมการสอบเทียบกับสถานีจริงผ่าน **OpenAQ v3** (`4` สถานี = `0.20%` ของเพดานรายชั่วโมง) + `s3://openaq-data-archive/` / **Air4Thai** (แปลง `-1 -> NaN`) และตารางบันทึกการคัดกรองเหตุการณ์โดยมนุษย์ (human-in-the-loop incident qualification log) ใน DuckDB
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: เงื่อนไขสองชั้นช่วยขจัดปัญหาการเทรนซ้ำถี่เกินเหตุในช่วงมรสุม ขณะที่ยังป้องกันการเปลี่ยนแปลงของโครงสร้างการปล่อยมลพิษจริงได้ การจัดการ alias `Champion`/`Challenger` และ conformal calibration เพิ่มโค้ดเพียงเล็กน้อย (~100 บรรทัดของ Python) แต่รับประกันการย้อนกลับได้ทันทีแบบไม่มี downtime และการสื่อสารความไม่แน่นอนอย่างตรงไปตรงมาในช่วงฝุ่นวิกฤต

#### ADR-4 (เป้าหมายจากสถานีตรวจวัดจริง: ค่ามัธยฐานสถานีแทนที่ CAMS เป็น `y`)
- **บริบท (Context)**: ในระยะแรกของ Level 1–3 ระบบเทรนและปรับเทียบกับค่า `pm2_5` ของ Open-Meteo ซึ่งเป็นผลลัพธ์จากแบบจำลอง CAMS `0.4°` ทำให้โมเดลเรียนรู้ที่จะเลียนแบบ CAMS และค่า `SS_CAMS` แบบสดกลายเป็นการเทียบพยากรณ์ CAMS กับค่า CAMS ในเวลาต่อมา
- **การตัดสินใจ (Decision)**: เปลี่ยนค่าเป้าหมาย `y` เป็นค่ามัธยฐานรายชั่วโมงของ $\text{PM}_{2.5}$ จากสถานีตรวจวัดอ้างอิงของกรมควบคุมมลพิษ (PCD) ต่อจังหวัด (`configs/stations.yaml`; เฉพาะ Air4Thai `stationType: GROUND`) โดยใช้ Air4Thai history API แบบไม่ต้องใช้คีย์ (เก็บย้อนหลัง ~75 วัน) เป็นแหล่งหลัก และใช้ OpenAQ AWS Open Data Archive (`s3://openaq-data-archive/`) แบบไม่ต้องใช้คีย์สำหรับข้อมูลย้อนหลังหลายปีเมื่อจับคู่ `openaq_location_ids` แล้ว (ให้สิทธิ์ Air4Thai ก่อนเมื่อมีข้อมูลซ้อนกัน) ส่วน CAMS คงไว้เป็นตัวแปรประกอบ (`cams_pm2_5_forecast`, `cams_pm2_5_current`, `station_cams_bias_current`) และตัวอ้างอิง `SS_CAMS` ช่วงข้อมูลขาดหายไม่เกิน 3 ชั่วโมงจะถูก interpolate เฉพาะสำหรับสร้าง lag feature เท่านั้นและไม่นำมาคำนวณเป็น target หรือ actual
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: ค่า `SS_CAMS > 0` สะท้อนการเอาชนะ CAMS ในการพยากรณ์ค่าที่สถานีวัดได้จริง หากยังไม่จับคู่ OpenAQ IDs ประวัติเทรนจะจำกัดราว 75 วัน เดิมประวัติสถานีบน CI runner แบบชั่วคราวไม่สะสมเกินรอบดึง 10 วัน *(ซึ่งได้รับการแก้ไขและแทนที่แล้วโดย **ADR-7** ผ่านการจัดเก็บ Parquet รายเดือนถาวรบน Hugging Face Dataset)* และยังต้องตรวจสอบมาตรฐานการประทับเวลารายชั่วโมงระหว่าง Air4Thai กับ OpenAQ เพิ่มเติม

#### ADR-5 (ฟีเจอร์แหล่งกำเนิดมลพิษ: จุดความร้อน FIRMS, Back-Trajectory, ละอองลอย และตัวแทนการจราจร)
- **บริบท (Context)**: ความเสี่ยงข้อ #5 (ข้อจำกัดการคาดการณ์นอกช่วงของ GBDT เมื่อฝุ่นฤดูเผาเกิน `100 µg/m³`) ไม่สามารถแก้ได้ด้วยสภาพอากาศและค่า lag เพียงอย่างเดียว โมเดลต้องการสัญญาณของแหล่งกำเนิดมลพิษโดยตรง
- **การตัดสินใจ (Decision)**: นำเข้าจุดความร้อนจาก NASA FIRMS (VIIRS NOAA-20 + MODIS) ในกรอบพิกัด `92–110°E, 5–24°N` โดยการพยากรณ์สดใช้ฟีดย้อนหลัง 7 วันแบบไม่ต้องใช้คีย์ ส่วนข้อมูลย้อนหลังใช้ `MAP_KEY` area API สร้างฟีเจอร์จำนวนไฟและค่า FRP ตามรัศมี, ทิศต้นลม (upwind-weighted) และเส้นทางลมย้อนหลัง 48 ชม. (back-trajectory) พร้อมเผื่อความหน่วงข้อมูล NRT 3 ชม. เพิ่ม `aerosol_optical_depth` และ `dust` ในการเรียก Open-Meteo Air Quality เดิม (รวม 9 ตัวแปร ยังคงน้ำหนัก 1 call) รวมถึง `cams_no2_current`, `cams_co_current` และตัวแทนชั่วโมงเร่งด่วนตามปฏิทินกรุงเทพฯ ชั่วโมงที่อยู่นอกช่วงข้อมูล FIRMS จะคงค่าเป็น `NaN` ไม่แทนด้วย `0`
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: การพยากรณ์สดไม่เพิ่มโควตาและไม่ต้องใช้ CI secret แต่การดึงประวัติย้อนหลังต้องใช้ `FIRMS_MAP_KEY` ฟรี เส้นทางลมย้อนหลังคำนวณจากจุดเมืองจุดเดียวโดยไม่รวมการเคลื่อนที่แนวดิ่ง และไม่มีการระบุประเทศต้นทางของจุดไฟ ค่า AOD เป็นค่าจากแบบจำลอง CAMS และไม่มีฟีดจราจรจริงแบบฟรี บนข้อมูลนอกฤดูฝุ่น 75 วันฟีเจอร์ที่ไม่ใช่ไฟยังไม่เพิ่มความแม่นยำอย่างมีนัยสำคัญ ส่วนฟีเจอร์ไฟรอการประเมินผลเมื่อมีประวัติ FIRMS ช่วงฤดูเผา (ก.พ.–เม.ย.)

#### ADR-6 (การแจกจ่ายโมเดลแชมเปียนผ่าน Hugging Face Hub แบบไร้ Pickle)
- **บริบท (Context)**: เดิมการเทรนบันทึกไฟล์ pickle ไว้ใน `mlruns/` บนเครื่อง Local ที่ถูก git-ignore ไว้ ทำให้งานพยากรณ์รายชั่วโมงต้องใช้สูตร fallback (CAMS + persistence) เสมอ และเดิมคัดเลือกเฉพาะระหว่าง LightGBM สองแบบ ทั้งที่บนข้อมูลจริงบางช่วง `Ridge` หรือแม้แต่ persistence ทำคะแนนได้ดีกว่า
- **การตัดสินใจ (Decision)**: โมดูล `pm25_ops.modeling.hub_registry` ทำ cross-validation โมเดลที่ให้บริการได้ทุกตัว (persistence, 24h seasonal naive, raw CAMS, `Ridge`, `LightGBM` direct และ `LightGBM` CAMS-residual) เลือกตัวที่มี out-of-fold MAE ต่ำที่สุด รีฟิตบนข้อมูลทั้งหมด และสอบเทียบช่วงความเชื่อมั่น split-conformal 80%/90% จากความคลาดเคลื่อน out-of-fold จากนั้นส่งออกเป็น `model.json` ร่วมกับไฟล์ text ของ LightGBM โดยไม่ใช้ pickle เลย แล้วเผยแพร่ขึ้น Hugging Face model repo (`PM25_MODEL_REPO`) งานรายชั่วโมงจะดึงโมเดลโดยยึด commit SHA ที่ Hub รายงาน และ fallback เป็นรายแถวเมื่อโมเดลไม่สามารถพยากรณ์ได้ ส่วน `MLflow` (`pm25_ops.modeling.registry`) ยังคงใช้ติดตามการทดลองบนเครื่อง Local
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: Repo สาธารณะไม่ต้องใช้ CI secret ตอนดึงมาให้บริการ (ใช้ `HF_TOKEN` เฉพาะตอนเผยแพร่) การโหลดไฟล์ JSON/text ปลอดภัยจากการรันโค้ดแปลกปลอม และการเทรนซ้ำรายสัปดาห์ใน CI ทำงานอัตโนมัติได้เต็มรูปแบบเมื่อเชื่อมกับประวัติถาวรใน ADR-7 โมเดลแชมเปียนอาจเปลี่ยนเมื่อข้อมูลฤดูเผาเข้ามา ซึ่งไฟล์ registry จะบันทึกผล CV ของทุกตัวเลือกไว้ให้ตรวจสอบได้

#### ADR-7 (การจัดเก็บประวัติถาวรบน Hugging Face Dataset)
- **บริบท (Context)**: GitHub Actions runner เป็นดิสก์ชั่วคราว ทำให้งานรายชั่วโมงทุกรอบเริ่มจาก DuckDB ว่างเปล่า ประวัติสถานีจริงไม่สะสมเกินกรอบ ~75 วันของ Air4Thai งาน CI ไม่มีข้อมูลสำหรับเทรนซ้ำ และการรีรันงานเก่าอาจเขียนทับคำพยากรณ์เดิมด้วยข้อมูลที่เพิ่งมาถึงภายหลัง
- **การตัดสินใจ (Decision)**: โมดูล `pm25_ops.storage.hf_history` จะดึงไฟล์ `history/{table}/{YYYY-MM}.parquet` จาก Hugging Face Dataset สาธารณะ (`HF_DATASET_REPO`) เข้า DuckDB ก่อนพยากรณ์ด้วยคำสั่ง `INSERT OR IGNORE` จากนั้นจึงพยากรณ์และปรับเทียบ (คำพยากรณ์เป็นแบบ write-once ต่อ `(city, issue time, horizon)`) แล้วอัปโหลดไฟล์ Parquet รายเดือนแบบ byte-deterministic พร้อมโฟลเดอร์ `ledgers/` ของแดชบอร์ดกลับขึ้นไป คำสั่ง `push` จะปฏิเสธการทำงานหากฐานข้อมูลไม่ได้ผ่านการ `pull` ประวัติเดิมมาก่อน และเวิร์กโฟลว์รายสัปดาห์ (`retrain_champions.yml`) จะใช้ประวัตินี้ในการเทรนและเผยแพร่แชมเปียนใหม่ (ADR-6)
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: การแบ่งไฟล์ Parquet รายเดือนจำกัดการเปลี่ยนแปลงรายชั่วโมงไว้เฉพาะไฟล์เดือนปัจจุบันซึ่ง Git-LFS จัดการได้มีประสิทธิภาพ การใช้ concurrency group เดียวกันป้องกันการเขียนทับกันระหว่างงานรายชั่วโมงและงาน backfill และการใช้ Dataset สาธารณะสอดคล้องกับแหล่งข้อมูลเปิด (PCD, Open-Meteo/CAMS, NASA FIRMS) พร้อมระบุการอ้างอิงแหล่งที่มาไว้ใน dataset card

#### ADR-8 (คำอธิบายคำพยากรณ์แบบบวกตรงตัว — Exact, Additive Forecast Explanations)
- **บริบท (Context)**: แดชบอร์ดสาธารณะเดิมแสดงเพียงค่าพยากรณ์แต่ไม่อธิบายเหตุผล และแสดงค่าตรวจวัดของเมืองเป็นตัวเลขเดียวโดยไม่เปิดเผยรายสถานี ผู้ใช้งานจึงไม่ทราบว่าค่าฝุ่นที่สูงมาจากค่าล่าสุด, แบบจำลอง CAMS, สภาพอากาศปิด หรือจุดความร้อน
- **การตัดสินใจ (Decision)**: โมดูล `pm25_ops.modeling.explain` คำนวณค่าผลกระทบของแต่ละฟีเจอร์ที่บวกรวมกันได้เท่ากับค่าพยากรณ์ตรงตัว (`base_value + sum(contribution) == y_pred`) โดย `Ridge` ใช้สูตร linear SHAP แบบ exact, `LightGBM` ใช้ TreeSHAP ในตัว (`pred_contrib=True`) และโมเดลฐาน/fallback ใช้ค่าน้ำหนักของตัวเอง งานรายชั่วโมงจะอธิบายคำพยากรณ์ล่าสุดของทุกจังหวัดและทุก horizon ลง `explanations.parquet` (รวมถึงบันทึกฟีเจอร์ที่โมเดลไม่ได้ใช้ด้วย `in_model = False`) และบันทึกค่าตรวจวัดรายสถานีลง `station_readings.parquet` แดชบอร์ดจัดกลุ่มเป็น 6 ปัจจัยหลัก พร้อมกราฟ waterfall, ประโยคภาษาคนทั่วไป, แท่งเปรียบเทียบรายสถานีรอบค่ามัธยฐาน และการ์ดสภาพแวดล้อม
- **ผลลัพธ์และข้อแลกเปลี่ยน (Consequences & Trade-offs)**: ไม่ต้องเพิ่ม dependency ใหม่ (ไม่ใช้แพ็กเกจ `shap`) และคำอธิบายตรงกับโมเดลที่ให้บริการ 100% เพราะคำนวณจากพารามิเตอร์ชุดเดียวกัน ทั้งนี้ค่าผลกระทบคือความสัมพันธ์ภายใต้โมเดล ไม่ใช่การพิสูจน์สาเหตุทางเคมีฟิสิกส์ (ซึ่งแดชบอร์ดระบุไว้อย่างชัดเจนทั้งภาษาไทยและอังกฤษ) และเก็บคำอธิบายเฉพาะคำพยากรณ์ล่าสุดเพื่อควบคุมขนาดข้อมูลถาวร

### 5.2 โครงสร้าง Repository เชิงรูปธรรม

```text
MLOps-project-1/
├── configs/
│   ├── cities.yaml                 # 7 active Thai cities (Bangkok, Chiang Mai, Chiang Rai, Nan, Khon Kaen, Hat Yai, Rayong)
│   ├── stations.yaml               # Thai PCD Air4Thai GROUND reference monitors & OpenAQ location IDs
│   └── thresholds.yaml             # 37.5 / 55.4 / 75.1 ug/m3, hysteresis (2h persist, 6h cooldown), drift gates
├── research/                       # Verified framing artifacts (do not break quota_check.py)
│   ├── concept-charter.md
│   ├── data-audit.md
│   ├── quota_check.py
│   ├── sota-review.md
│   └── methodology.md
├── docs_th/                        # Thai translations of framing-dossier.md & research artifacts
├── src/pm25_ops/
│   ├── config.py                   # YAML config loaders & active_city_ids() single source of truth
│   ├── ingestion/
│   │   ├── open_meteo.py           # Keyless httpx client, quarterly chunker, 1 req/s pacer, retry/backoff
│   │   ├── stations.py             # Air4Thai keyless history + OpenAQ S3 archive station median builder (ADR-4)
│   │   ├── openaq_air4thai.py      # OpenAQ v3 / Air4Thai snapshot & -1 -> NaN coercion
│   │   ├── firms.py                # NASA FIRMS keyless 7d live & MAP_KEY historical hotspot ingestion (ADR-5)
│   │   └── schemas.py              # Pandera DataFrameModels (AQ, Weather, Predictions, Actuals)
│   ├── storage/
│   │   ├── duckdb_store.py         # Idempotent UPSERTs, point-in-time joins, Parquet export/sync
│   │   └── hf_history.py           # Monthly Parquet pull/push persistence to Hugging Face Dataset (ADR-7)
│   ├── features/
│   │   ├── pipeline.py             # Lags, cyclical BKK time, python-holidays("TH"), wind u/v, CAMS bias/residual
│   │   └── fire.py                 # Radius/upwind fire counts, 48h back-trajectory, AOD/NO2/CO & traffic proxy
│   ├── modeling/
│   │   ├── baselines.py            # Persistence, 24h Seasonal Naive, raw CAMS Global, Ridge
│   │   ├── train.py                # Expanding-window CV, LightGBM, MLflow Tracking
│   │   ├── multicity.py            # Global vs. per-city fleet LightGBM benchmark
│   │   ├── conformal.py            # Split conformal + EnbPI / ACI 80% & 90% prediction intervals
│   │   ├── continuous_train.py     # Dual-gate CT orchestrator + Golden Event validation
│   │   ├── hub_registry.py         # Pickle-free champion CV selection, export & Hugging Face Hub push/pull (ADR-6)
│   │   ├── registry.py             # Local MLflow Model Registry Champion / Challenger / rollback helpers
│   │   ├── explain.py              # Exact additive forecast explanations (linear SHAP / TreeSHAP, ADR-8)
│   │   └── golden_events.py        # Automated replay harness for all 8 dated Golden Reference Events
│   ├── scoring/
│   │   └── hourly_job.py           # Hourly ingestion, HF champion scoring, explanations, reconciliation & alerts
│   ├── serving/
│   │   └── api.py                  # FastAPI (/predict, /health, /metrics) + Pydantic schemas + model loader
│   └── monitoring/
│       ├── drift.py                # Evidently DataDriftPreset + RegressionPreset + dual-gate evaluator
│       ├── alerts.py               # Episode grouping, 2h persistence, 6h cooldown
│       └── hitl.py                 # DuckDB-backed human-in-the-loop incident qualification log
├── app/
│   ├── dashboard.py                # Public 5-tab bilingual Streamlit UI (Streamlit Community Cloud & local)
│   ├── content.py                  # Thai/English copy, city names, health advice & driver labels
│   └── build_static.py             # Zero-dependency Static HTML + inline SVG builder (GH Pages & HF Static)
├── docker/
│   ├── Dockerfile.api              # Lean CPU Python 3.11 + FastAPI/Uvicorn
│   ├── Dockerfile.space            # Retained for self-hosted Docker or HF PRO Spaces (port 7860)
│   ├── docker-compose.yml          # Local stack: mlflow + api + streamlit
│   └── docker-compose.observability.yml  # Opt-in local-only: Prometheus (Apache-2.0) + Grafana (AGPL-3.0-only)
├── .github/workflows/
│   ├── ci.yml                      # Ruff (app/src/tests), quota_check.py, pytest & static build smoke check
│   ├── hourly_score.yml            # Hourly cron: HF history pull -> score 7 cities -> reconcile -> HF push
│   ├── retrain_champions.yml       # Weekly cron: HF history pull -> retrain champions -> HF Model Hub push
│   ├── backfill_history.yml        # Manual dispatch: backfill 2yr CAMS/weather + 75d Air4Thai for new cities
│   ├── deploy_pages.yml            # Hourly static dashboard build -> GitHub Pages (+ optional HF Static Space)
│   └── continuous_train.yml        # L3 CT: drift gate check -> retrain Challenger -> Golden Events -> promote
├── tests/
│   ├── test_schemas.py             # Pandera negative/null/sentinel -1 & UTC tests
│   ├── test_leakage.py             # Point-in-time forecast_issue_time_utc leakage guards
│   ├── test_cities.py              # Active city & station registry consistency checks
│   ├── test_api.py                 # FastAPI schema & p95 < 250 ms latency SLA test
│   └── test_golden_events.py       # Regression suite across the 8 Golden Reference Events (+ unit/e2e suites)
└── framing-dossier.md
```

### 5.3 โครงสร้างการเชื่อมต่อบริการ (Local Docker Compose + Zero-CC Cloud)

```mermaid
flowchart LR
    subgraph Sources["แหล่งข้อมูลเปิดฟรี (Zero CC)"]
        OM_AQ["Open-Meteo Air Quality API<br/>(CAMS Global 0.4 deg, 9 vars, keyless)"]
        OM_WX["Open-Meteo Weather &<br/>Historical Forecast APIs (keyless)"]
        STN["Air4Thai PCD History &<br/>OpenAQ AWS S3 Archive (Station Target)"]
        FIRMS["NASA FIRMS Hotspots<br/>(Keyless 7d live / MAP_KEY history)"]
        HOL["python-holidays TH<br/>(MIT, ออฟไลน์ 100%)"]
    end

    subgraph LocalOrCI["Local Docker Compose & GitHub Actions (CPU, 7 จังหวัด)"]
        ING["Ingestors + Pandera Guard<br/>(Backfill 1 req/s; ดึงสดรายชั่วโมง)"]
        DB[("DuckDB + Monthly Parquet<br/>(คลังข้อมูล UPSERT แบบ Idempotent)")]
        SCORE["Hourly Scoring & Explainability<br/>(hourly_job.py + exact SHAP)"]
        TRAIN["Weekly Retrain & CT Pipeline<br/>(Baselines, Ridge, LightGBM + Conformal)"]
        MLF["MLflow Tracking & Local Registry<br/>(Champion / Challenger)"]
        API["FastAPI + Uvicorn Container<br/>(/predict, /health, /metrics)"]
        MON["Evidently Drift + Dual-Gate<br/>(Covariate vs Regime Residuals)"]
    end

    subgraph PublicCloud["คลังข้อมูลถาวรและแดชบอร์ดสาธารณะฟรี (Zero-CC, นโยบาย 2026)"]
        HF_DS[("HF Dataset Repo (HF_DATASET_REPO)<br/>ประวัติรายเดือน + Parquet Ledgers")]
        HF_MOD[("HF Model Hub (PM25_MODEL_REPO)<br/>โมเดลแชมเปียน JSON/Text ไร้ Pickle")]
        ST_CLOUD["Streamlit Community Cloud<br/>(แดชบอร์ดสองภาษา 5 แท็บแบบโต้ตอบ)"]
        PAGES["GitHub Pages / HF Static Space<br/>(เว็บ HTML + SVG ออนไลน์ตลอดเวลา)"]
    end

    subgraph OptLocal["โปรไฟล์เสริมเฉพาะเครื่อง Local"]
        PROM["Prometheus (Apache-2.0)"]
        GRAF["Grafana (AGPL-3.0-only, Local Only)"]
    end

    OM_AQ --> ING
    OM_WX --> ING
    STN --> ING
    FIRMS --> ING
    HOL --> ING
    ING --> DB
    HF_DS <-->|"Pull / Push Monthly Parquet"| DB
    DB --> SCORE
    HF_MOD -->|"Pinned SHA Pull"| SCORE
    SCORE --> HF_DS
    DB --> TRAIN
    TRAIN --> MLF
    TRAIN -->|"Weekly Champion Push"| HF_MOD
    MLF --> API
    DB --> API
    DB --> MON
    MON -->|"ผ่านเกณฑ์ Dual-Gate"| TRAIN
    MON --> HF_DS
    HF_DS --> ST_CLOUD
    HF_DS --> PAGES
    API -.-> PROM
    PROM -.-> GRAF
```

---

## 6. ทะเบียนความเสี่ยงและรูปแบบความล้มเหลว (Risk & Failure-Mode Register)

| ความเสี่ยง (Risk) | ตัวกระตุ้น (Trigger) | ผลกระทบเชิงปฏิบัติการ (Impact) | แนวทางป้องกันและบรรเทา (Concrete Mitigation) |
| :--- | :--- | :--- | :--- |
| **1. โควตา Open-Meteo เต็มหรือโดนระงับจาก Burst** | ดึง backfill 5 จังหวัดแบบไม่หน่วงเวลา (`782.14 > 600/min`) หรือบั๊กลูปดึงข้อมูลทุก `1 วินาที` (หมดโควตารายวันใน `41.7 นาที`) | เกิด HTTP `429` และถูกบล็อกชั่วคราว ทำให้ข้อมูลพยากรณ์สดขาดช่วง | บังคับหน่วง `1 req/s` ตอน backfill (`394.29/min < 600`), คงหน้าต่างดึงสดที่ `4 วัน × 7 ตัวแปร = 1.0 call/จังหวัด/endpoint`, รันผ่าน cron รายชั่วโมงเท่านั้น และตรวจผ่าน `research/quota_check.py` ใน CI |
| **2. Training-Serving Skew ระหว่าง Reanalysis กับพยากรณ์สด** | เทรนโมเดลด้วย ERA5 (`archive-api`) ที่สะอาด แต่รันจริงกับพยากรณ์ NWP สด (`forecast`) ที่มีความคลาดเคลื่อน | ค่า MAE ใช้งานจริงพุ่งสูงแบบเงียบเชียบที่ระยะ `+24h` ช่วงเกิดพายุหรืออุณหภูมิผกผัน | เทรนและตรวจสอบด้วย `historical-forecast-api` เท่านั้น เก็บ ERA5 ไว้เฉพาะการทดลองเปรียบเทียบ skew แบบออฟไลน์ และห้ามดึง ERA5 เป็นค่าจริงช่วง 0–5 วันล่าสุด |
| **3. การลดทอนค่าพีคของ CAMS `0.4°` และรอยต่ออัปเดตทุก 12 ชม.** | ค่าฝุ่นระดับถนนพุ่งเฉพาะจุดในกรุงเทพฯ/เชียงใหม่ หรือการปรับข้อมูลรอบ `00:00`/`12:00 UTC` ของ CAMS | พยากรณ์ค่าฝุ่นเมืองต่ำเกินจริง หรือเกิดแจ้งเตือนผิดพลาดช่วงรอยต่อรอบอัปเดต | ตั้งกรอบให้ `LightGBM` ทำนายส่วนต่างเทียบ CAMS ($\Delta_{t+h}$), บันทึก `forecast_issue_time_utc`, ใช้กฎ hysteresis (`2 ชม.` ต่อเนื่อง + cooldown `6 ชม.`) และเพิ่มการสอบเทียบ OpenAQ/Air4Thai ใน L3 |
| **4. แจ้งเตือน Drift ลวงและการเทรนซ้ำพร่ำเพรื่อ** | ฝนตกชะล้างช่วงมรสุม (พายุยางิ, Event #6) หรือวันหยุดสงกรานต์/ปีใหม่ (Events #5, #7) ทำให้ค่า PSI/KS พุ่งสูง | เกิด alert fatigue และการเทรนซ้ำบนช่วงอากาศสะอาดระยะสั้นทำให้ความแม่นยำฤดูฝุ่นพัง | แยก covariate drift ดิบ (แสดงเป็นป้ายข้อมูลเท่านั้น) ออกจาก **residual drift แยกตามระบอบสภาพอากาศ**; สั่ง CT เฉพาะเมื่อ MAE 7 วัน `> 1.25x` baseline หรือ $SS_{\text{CAMS}} < 0$ ต่อเนื่อง `72 ชม.` |
| **5. เพดานการคาดการณ์นอกช่วง (Extrapolation) ของ GBDT** | ค่าฝุ่นฤดูเผาพุ่งสูงเป็นประวัติการณ์ (`> 100 µg/m³`, เชียงใหม่ Event #2) เกินกว่าค่าสูงสุดในชุดเทรน | ค่าพยากรณ์ชนเพดานนิ่ง ทำให้พลาดแจ้งเตือนระดับสีแดง/อันตราย | เปรียบเทียบเป้าหมายแบบ CAMS-residual $\Delta_{t+h} = y_{t+h} - \hat{y}^{\text{CAMS}}_{t+h}$ (ให้แบบจำลองฟิสิกส์ CAMS แบกฐานระดับสูง) และเพิ่มช่วงความเชื่อมั่น `EnbPI`/`ACI` ใน Level 3 |
| **6. การรั่วไหลของข้อมูลอนาคตหรือแถวซ้ำเมื่อจับคู่ค่าจริงล่าช้า** | GitHub Actions รีรันซ้ำเมื่อล้มเหลว หรือ join ตารางเวลาแบบไม่ระวังจนดึงพยากรณ์อากาศอนาคตเข้ามา | ผล CV ออฟไลน์ดีเกินจริง หรือแถวคำทำนายซ้ำซ้อนทำให้ค่า MAE เคลื่อนที่เพี้ยน | บังคับ `UPSERT` แบบ idempotent ด้วยคีย์ `(city_id, forecast_issue_time_utc, target_time_utc, horizon_h)` และรัน `test_leakage.py` ตรวจ point-in-time อัตโนมัติ |
| **7. กับดักแหล่งข้อมูลสถานีวัดจริงเสริม (Optional L3)** | OpenAQ v3 ถูกตัดที่ `limit=1000` / ติด `429`, หรือ Air4Thai คืนค่า `-1` แทนค่าว่าง / ติดปัญหาใบรับรอง TLS | ค่า residual สอบเทียบเพี้ยน (เช่น `-1 µg/m³`) หรือไปป์ไลน์ L3 ขัดข้อง | ดึงข้อมูลย้อนหลังหลายปีของ OpenAQ ผ่าน `s3://openaq-data-archive/` (`--no-sign-request`), เคารพ Header `x-ratelimit-*`, แปลง `-1 -> NaN` ใน Pandera และออกแบบให้สตรีม L3 ไม่บล็อกระบบหลัก |
| **8. การปนเปื้อนสัญญาอนุญาตในสแตกสาธารณะ** | นำ `Grafana` (`AGPL-3.0-only`) ไปรวมใน HF Space หรือนำ `alibi-detect` (`BSL-1.1`) มาใช้งาน | ทำลายข้อกำหนดสแตกแกนหลักแบบ Permissive OSI | ยึด UI สาธารณะบน `Streamlit` + `Evidently` (`Apache-2.0`); แยก `Grafana` ไว้ใน `docker-compose.observability.yml` เฉพาะ Local และตรวจ Legacy Watchlist ทุกครั้งตอนรีวิว PR |
| **9. การรีเซ็ตดิสก์ชั่วคราวของ Container** | Hugging Face Space สร้างใหม่/เข้าโหมดหลับ หรือ GitHub Actions runner ถูกทำลายหลังจบงาน | สูญเสียประวัติตาราง Pred-vs-Actual แบบสดและแนวโน้ม drift | ซิงก์ไฟล์ Parquet แบบแบ่งพาร์ติชันและรายงาน HTML ของ Evidently ไปเก็บถาวรบน Hugging Face Dataset repo ฟรี (หรือ Git artifact) ทุกชั่วโมง และโหลดเข้า DuckDB เมื่อ Space เริ่มทำงาน |

---

## 7. รายการตรวจสอบเริ่มลงมือพัฒนาวันแรก (Day-1 Implementation Kickoff Checklist)

ดำเนินการตามลำดับทีละขั้นเพื่อเปลี่ยนจากเอกสารกรอบงานสู่ระบบ **Level 1 (กรุงเทพฯ)** ที่ทำงานได้จริงและผ่านการทดสอบภายในวันแรก:

- [ ] **ขั้นที่ 1 — ตรวจสอบโควตาและเกณฑ์คุณภาพของ Workspace (2 นาที)**
  รันสคริปต์ตรวจสอบโควตาที่ผ่านการยืนยันแล้ว:
  ```bash
  python research/quota_check.py
  ```
  *เกณฑ์ผ่าน:* ออกจากโปรแกรมด้วยโค้ด `0` และแสดงข้อความ `QUOTA_OK: 2-city steady=96/10000/day (0.96%)...`

- [ ] **ขั้นที่ 2 — ติดตั้งสภาพแวดล้อม Python และสร้างโครงสร้างโฟลเดอร์ (10 นาที)**
  สร้าง Python 3.11 virtual environment, ติดตั้งไลบรารี Permissive OSS แกนหลัก (`duckdb`, `pandas`, `pyarrow`, `pandera`, `httpx`, `holidays`, `scikit-learn`, `lightgbm`, `statsforecast`, `mlflow`, `fastapi`, `uvicorn`, `evidently`, `streamlit`, `pytest`) และสร้างโครงสร้างโฟลเดอร์ `src/pm25_ops/`, `configs/`, `docker/` และ `tests/` ตามหัวข้อ 5.2
  *(Levels 1–2 ไม่ต้องใช้ API key ใดๆ หากวางแผนทำ Level 3 OpenAQ v3 calibration สามารถลงทะเบียนรับคีย์ฟรีด้วยอีเมลที่ [OpenAQ Explorer](https://explore.openaq.org/register) แล้วเก็บในตัวแปร `OPENAQ_API_KEY` ใน `.env`)*

- [ ] **ขั้นที่ 3 — เขียนสัญญาข้อมูล Pandera และ Unit Tests ก่อนเริ่มดึงข้อมูล (15 นาที)**
  สร้าง `src/pm25_ops/ingestion/schemas.py` เพื่อบังคับเวลาแบบ UTC, ค่ามลพิษไม่ติดลบ (`pm2_5 >= 0`), `0 <= relative_humidity_2m <= 100`, `boundary_layer_height >= 0` และเพดานอัตราค่าว่าง พร้อมเขียน `tests/test_schemas.py` และ `tests/test_leakage.py`:
  ```bash
  pytest tests/test_schemas.py tests/test_leakage.py -v
  ```
  *เกณฑ์ผ่าน:* การทดสอบ schema และ point-in-time leakage ผ่านทั้งหมด (`0` ข้อผิดพลาด)

- [ ] **ขั้นที่ 4 — รันการดึงข้อมูลย้อนหลัง 2 ปีของกรุงเทพฯ แบบแบ่งชุดครั้งเดียว (15 นาที)**
  พัฒนา `src/pm25_ops/ingestion/open_meteo.py` ด้วยการแบ่ง 8 ชุดรายไตรมาส (`6×91` + `2×92` วัน) และ **หน่วงเวลา `1 req/s`** เพื่อดึง **Air Quality**, **Historical Forecast** และ **ERA5 Archive** (เพื่อวินิจฉัยเท่านั้น) สำหรับกรุงเทพฯ (`13.7563°N, 100.5018°E`) ลงใน DuckDB + Parquet (`24` HTTP requests, `156.43` weighted calls = `1.56%` ของเพดานรายวัน, `17,520` แถวรายชั่วโมง):
  ```bash
  python -m pm25_ops.ingestion.open_meteo --city bangkok --days 730 --pace-sec 1.0
  ```
  *เกณฑ์ผ่าน:* บันทึกข้อมูลกรุงเทพฯ ที่ผ่านการตรวจแล้วครบ `17,520` แถวใน DuckDB/Parquet โดยมี Pandera error เป็น `0` และเชื่อมตารางวันหยุด `python-holidays("TH")` แบบออฟไลน์เรียบร้อย

- [ ] **ขั้นที่ 5 — เปรียบเทียบ Baselines, ทดลอง Skew Ablation และเทรน LightGBM ใน MLflow (30 นาที)**
  พัฒนา expanding-window CV สำหรับระยะ `+6h` และ `+24h` โดยบันทึกผลของ **Persistence**, **24h Seasonal Naive**, **raw CAMS Global**, **`Ridge`** และ **`LightGBM`** (เทียบแบบทำนายตรงกับ CAMS-residual $\Delta_{t+h}$ พร้อมรันเปรียบเทียบ ERA5-vs-Historical-Forecast 1 รอบ) ลง MLflow Tracking บนเครื่อง Local:
  ```bash
  mlflow ui --port 5000
  python -m pm25_ops.modeling.train --city bangkok --horizons 6 24
  ```
  *เกณฑ์ผ่าน:* ไปป์ไลน์ `LightGBM` ที่ชนะต้องได้ค่า **`SS_CAMS > 0`** ในภาพรวม และชนะทั้ง Persistence กับ 24h Seasonal Naive ทั้งค่า MAE รวมและค่า peak-episode MAE (`> 37.5 µg/m³` และ `> 55.4 µg/m³`)

- [ ] **ขั้นที่ 6 — ทดสอบย้อนหลังบนเหตุการณ์อ้างอิงทองคำของกรุงเทพฯ ใน Level 1 (15 นาที)**
  รัน `tests/test_golden_events.py` ครอบคลุมเหตุการณ์กรุงเทพฯ **#1** (วิกฤตฝุ่น ม.ค. 2025), **#3** (ภาวะอุณหภูมิผกผันสั่ง WFH ก.พ. 2024), **#5** (พายุฤดูร้อนและสงกรานต์ เม.ย. 2025), **#7** (วันหยุดปีใหม่ ธ.ค. 2024–ม.ค. 2025) และ **#8** (รอยต่ออัปเดต CAMS ทุก 12 ชม.):
  ```bash
  pytest tests/test_golden_events.py -k bangkok -v
  ```
  *เกณฑ์ผ่าน:* คาดการณ์การก่อตัวของฝุ่นวิกฤตได้ล่วงหน้ากว่า naive baselines ในเหตุการณ์ #1/#3 และติดตามการลดลงช่วงฝนชะล้าง/วันหยุดได้แม่นยำโดยไม่แจ้งเตือนผิดพลาดในเหตุการณ์ #5/#7/#8

- [ ] **ขั้นที่ 7 — บรรจุ Container และตรวจสอบ SLA ของบริการ FastAPI (20 นาที)**
  สร้างและเปิดใช้งาน Docker Compose บนเครื่อง Local (`api` + `mlflow`) ตรวจสอบว่า `GET /health` คืนข้อมูล MLflow run ID ที่ใช้งานอยู่ และรัน `tests/test_api.py`:
  ```bash
  docker compose -f docker/docker-compose.yml up --build -d
  pytest tests/test_api.py -v
  ```
  *เกณฑ์ผ่าน:* `GET /health` คืน HTTP `200` พร้อม MLflow run ID และ timestamp ล่าสุดแบบ UTC; `POST /predict` ผ่านการตรวจ schema ด้วยความหน่วง **`p95 < 250 ms`** บนเครื่อง Local — ปิดจบ Level 1 vertical slice พร้อมต่อยอดสู่ Level 2 แบบหลายจังหวัดบน GitHub Actions และ Hugging Face Spaces
