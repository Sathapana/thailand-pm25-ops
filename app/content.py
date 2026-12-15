"""Plain-language copy for the public dashboard (Thai and English).

Kept apart from the rendering code so the wording can be reviewed and edited without
touching Streamlit logic. Keys are looked up with :func:`tr`.
"""

from __future__ import annotations

from typing import Any

LANGUAGES: dict[str, str] = {"th": "ไทย", "en": "English"}

# Thai Pollution Control Department (PCD) PM2.5 AQI bands, upper bound inclusive.
# Colors follow the PCD AQI legend; text on the badge is chosen for contrast.
PM25_LEVELS: tuple[dict[str, Any], ...] = (
    {
        "key": "very_good",
        "max": 15.0,
        "color": "#3bccff",
        "ink": "#0b2533",
        "th": "ดีมาก",
        "en": "Very good",
        "advice_th": "อากาศดีมาก ทำกิจกรรมกลางแจ้งและท่องเที่ยวได้ตามปกติ",
        "advice_en": "Very good air. Outdoor activities and travel are fine.",
    },
    {
        "key": "good",
        "max": 25.0,
        "color": "#92d050",
        "ink": "#14250a",
        "th": "ดี",
        "en": "Good",
        "advice_th": "อากาศดี ทำกิจกรรมกลางแจ้งได้ตามปกติ",
        "advice_en": "Good air. Outdoor activities are fine.",
    },
    {
        "key": "moderate",
        "max": 37.5,
        "color": "#ffe14d",
        "ink": "#2b2500",
        "th": "ปานกลาง",
        "en": "Moderate",
        "advice_th": (
            "คนทั่วไปทำกิจกรรมกลางแจ้งได้ กลุ่มเสี่ยง (เด็ก ผู้สูงอายุ ผู้มีโรคหัวใจ/ระบบหายใจ)"
            " ถ้ามีอาการ เช่น ไอ หายใจลำบาก ควรลดเวลาอยู่กลางแจ้ง"
        ),
        "advice_en": (
            "Fine for most people. Sensitive groups (children, older adults, heart or lung"
            " conditions) with symptoms should spend less time outdoors."
        ),
    },
    {
        "key": "unhealthy_sensitive",
        "max": 75.0,
        "color": "#ffa200",
        "ink": "#2e1d00",
        "th": "เริ่มมีผลกระทบต่อสุขภาพ",
        "en": "Starting to affect health",
        "advice_th": (
            "ควรลดหรือจำกัดกิจกรรมกลางแจ้ง ใส่หน้ากากกันฝุ่น (เช่น N95) เมื่อออกนอกอาคาร"
            " กลุ่มเสี่ยงควรอยู่ในอาคารเป็นหลัก"
        ),
        "advice_en": (
            "Cut down on outdoor activity and wear a dust mask (e.g. N95) outside."
            " Sensitive groups should mostly stay indoors."
        ),
    },
    {
        "key": "unhealthy",
        "max": float("inf"),
        "color": "#f04646",
        "ink": "#ffffff",
        "th": "มีผลกระทบต่อสุขภาพ",
        "en": "Unhealthy",
        "advice_th": (
            "ทุกคนควรหลีกเลี่ยงกิจกรรมกลางแจ้ง ใส่หน้ากากกันฝุ่นเมื่อต้องออกไป"
            " ถ้ามีอาการผิดปกติควรพบแพทย์"
        ),
        "advice_en": (
            "Everyone should avoid outdoor activity and wear a dust mask if going out."
            " See a doctor if you have symptoms."
        ),
    },
)

TEXT: dict[str, dict[str, str]] = {
    "page_title": {
        "th": "พยากรณ์ฝุ่น PM2.5 รายชั่วโมง กรุงเทพฯ และเชียงใหม่",
        "en": "Hourly PM2.5 Forecast for Bangkok and Chiang Mai",
    },
    "tagline": {
        "th": (
            "โปรเจ็คนี้**พยากรณ์ค่าฝุ่น PM2.5 ที่สถานีตรวจวัดของกรมควบคุมมลพิษจะวัดได้"
            " ล่วงหน้า 6 และ 24 ชั่วโมง** อัปเดตอัตโนมัติทุกชั่วโมง"
            " เพื่อให้รู้ล่วงหน้าว่าควรวางแผนออกนอกบ้าน ใส่หน้ากาก หรือเตรียมรับมือฝุ่นเมื่อไร"
        ),
        "en": (
            "This project **forecasts the PM2.5 that Thailand's Pollution Control Department"
            " ground stations will measure, 6 and 24 hours ahead**, refreshed automatically"
            " every hour, so people can plan outdoor time, masks and haze response in advance."
        ),
    },
    "why_title": {"th": "ทำไมต้องพยากรณ์ฝุ่น", "en": "Why forecast PM2.5?"},
    "why_body": {
        "th": (
            "- PM2.5 คือฝุ่นขนาดเล็กกว่า 2.5 ไมครอน เข้าลึกถึงปอดและกระแสเลือด"
            " เพิ่มความเสี่ยงโรคหัวใจและระบบหายใจ\n"
            "- ค่าฝุ่นเปลี่ยนเร็วมากในรอบวัน: กลางคืนอากาศนิ่ง ฝุ่นสะสม"
            " ช่วงเช้าและเย็นมีรถติด ส่วนภาคเหนือมีการเผาในที่โล่งช่วง ก.พ.–เม.ย."
            " ทำให้ค่าพุ่งเกิน 100 µg/m³ ได้\n"
            "- แอปทั่วไปแสดง **ค่าปัจจุบัน** แต่การตัดสินใจ (พาลูกไปโรงเรียน วิ่งตอนเย็น"
            " สั่งหยุดงานกลางแจ้ง) ต้องรู้ **ค่าในอีกหลายชั่วโมงข้างหน้า**\n"
            "- แบบจำลองโลก (CAMS) ให้ค่าพยากรณ์ฟรี แต่ละเอียดแค่ ~40 กม."
            " และคลาดจากค่าที่สถานีวัดจริงพอสมควร โปรเจ็คนี้ปรับให้ตรงกับสถานีในเมือง"
        ),
        "en": (
            "- PM2.5 is dust smaller than 2.5 microns. It reaches deep into the lungs and blood"
            " and raises the risk of heart and lung disease.\n"
            "- Levels swing within a day: still night air traps dust, rush hours add traffic"
            " smoke, and the north burns crops and forest in Feb–Apr, pushing levels past"
            " 100 µg/m³.\n"
            "- Most apps show the **current** value, but decisions (school runs, an evening run,"
            " pausing outdoor work) need the value **hours from now**.\n"
            "- The free global model (CAMS) forecasts PM2.5 on a ~40 km grid and often misses"
            " what city stations measure. This project corrects it toward the stations."
        ),
    },
    "how_read_title": {"th": "อ่านหน้านี้อย่างไร", "en": "How to read this page"},
    "how_read_body": {
        "th": (
            "1. เลือกเมือง แล้วดู **3 กล่องด้านบน**: ค่าที่วัดได้ล่าสุด, ค่าพยากรณ์อีก 6 ชม.,"
            " และอีก 24 ชม. พร้อมระดับสีตามเกณฑ์กรมควบคุมมลพิษ\n"
            "2. **กราฟ** แสดงค่าที่สถานีวัดได้ 48 ชม.ที่ผ่านมา (เส้นดำ)"
            " ต่อด้วยค่าพยากรณ์ 24 ชม.ข้างหน้า (เส้นน้ำเงิน) แถบน้ำเงินจางคือช่วงที่ค่าจริงน่าจะอยู่\n"
            "3. แท็บ **แม่นแค่ไหน** เทียบค่าที่เคยพยากรณ์กับค่าที่วัดได้จริงในภายหลัง"
            " แท็บ **ทำงานอย่างไร** อธิบายข้อมูลและโมเดล"
        ),
        "en": (
            "1. Pick a city and read the **three boxes**: the latest measurement, the forecast"
            " 6 h ahead and 24 h ahead, each with its Thai PCD color level.\n"
            "2. The **chart** shows what stations measured over the last 48 h (black) and the"
            " forecast for the next 24 h (blue). The light blue band is where the real value is"
            " likely to fall.\n"
            "3. The **How accurate?** tab compares past forecasts with what was measured later."
            " **How it works** explains the data and the model."
        ),
    },
    "city": {"th": "เมือง", "en": "City"},
    "language": {"th": "ภาษา / Language", "en": "ภาษา / Language"},
    "now_label": {"th": "วัดได้ล่าสุด", "en": "Latest measured"},
    "fc6_label": {"th": "พยากรณ์อีก 6 ชม.", "en": "Forecast in 6 h"},
    "fc24_label": {"th": "พยากรณ์อีก 24 ชม.", "en": "Forecast in 24 h"},
    "at_time": {"th": "เวลา", "en": "at"},
    "range": {"th": "น่าจะอยู่ระหว่าง", "en": "likely range"},
    "no_value": {"th": "ยังไม่มีข้อมูล", "en": "No data yet"},
    "advice_title": {"th": "คำแนะนำสำหรับช่วงนี้", "en": "What this means"},
    "advice_basis": {
        "th": "อิงจากค่าที่สูงสุดในพยากรณ์ 24 ชม.ข้างหน้า ({value} µg/m³ เวลา {time})",
        "en": "Based on the highest value in the next 24 h forecast ({value} µg/m³ at {time})",
    },
    "level_note": {
        "th": (
            "ระดับสีใช้เกณฑ์ PM2.5 ของกรมควบคุมมลพิษ (0–15 / 15.1–25 / 25.1–37.5 / 37.6–75 / >75 µg/m³)"
            " ซึ่งกำหนดจากค่าเฉลี่ย 24 ชม. ที่นี่นำมาใช้กับค่ารายชั่วโมงเพื่อให้อ่านง่าย"
        ),
        "en": (
            "Levels use the Thai PCD PM2.5 bands (0–15 / 15.1–25 / 25.1–37.5 / 37.6–75 / >75 µg/m³)."
            " The bands are defined on 24 h averages; here they are applied to hourly values"
            " for readability."
        ),
    },
    "chart_title": {
        "th": "48 ชั่วโมงที่ผ่านมา และ 24 ชั่วโมงข้างหน้า",
        "en": "Last 48 hours and next 24 hours",
    },
    "series_actual": {"th": "ค่าที่สถานีวัดได้", "en": "Measured at stations"},
    "series_forecast": {"th": "ค่าพยากรณ์", "en": "Forecast"},
    "series_band": {"th": "ช่วงที่ค่าจริงน่าจะอยู่", "en": "Likely range"},
    "series_cams": {"th": "แบบจำลองโลก CAMS (ไม่ปรับแก้)", "en": "Global model CAMS (uncorrected)"},
    "series_past_forecast": {"th": "ค่าที่เคยพยากรณ์ไว้", "en": "What was forecast"},
    "now_marker": {"th": "ตอนนี้", "en": "Now"},
    "axis_time": {"th": "เวลา (เวลาประเทศไทย)", "en": "Time (Bangkok, UTC+7)"},
    "axis_pm": {"th": "PM2.5 (µg/m³)", "en": "PM2.5 (µg/m³)"},
    "chart_caption": {
        "th": (
            "ค่าพยากรณ์แต่ละชั่วโมงมาจากรอบพยากรณ์ล่าสุดที่ครอบคลุมชั่วโมงนั้น:"
            " 6 ชม.แรกมาจากโมเดล +6 ชม. ส่วนที่เหลือมาจากโมเดล +24 ชม."
        ),
        "en": (
            "Each future hour shows the most recent forecast that covers it: the first 6 h come"
            " from the +6 h model, the rest from the +24 h model."
        ),
    },
    "table_toggle": {"th": "ดูเป็นตาราง", "en": "Show as table"},
    "tab_accuracy": {"th": "แม่นแค่ไหน", "en": "How accurate?"},
    "tab_how": {"th": "ทำงานอย่างไร", "en": "How it works"},
    "tab_ops": {"th": "สำหรับทีมดูแลระบบ", "en": "For operators"},
    "acc_intro": {
        "th": (
            "ทุกชั่วโมงระบบจะเก็บค่าที่พยากรณ์ไว้ แล้วนำมาเทียบกับค่าที่สถานีวัดได้จริงเมื่อถึงเวลานั้น"
            " ตัวเลขด้านล่างคิดจาก 7 วันล่าสุด"
        ),
        "en": (
            "Every forecast is stored and later compared with what the stations actually"
            " measured at that hour. Figures below cover the last 7 days."
        ),
    },
    "horizon": {"th": "พยากรณ์ล่วงหน้า", "en": "Forecast lead time"},
    "acc_error": {"th": "คลาดเฉลี่ย", "en": "Average miss"},
    "acc_error_help": {
        "th": "ค่าเฉลี่ยของ |ค่าพยากรณ์ − ค่าจริง| (MAE) ยิ่งน้อยยิ่งดี",
        "en": "Mean of |forecast − measured| (MAE). Lower is better.",
    },
    "acc_cams": {"th": "CAMS คลาดเฉลี่ย", "en": "CAMS average miss"},
    "acc_cams_help": {
        "th": "ถ้าใช้ค่าจากแบบจำลองโลก CAMS ตรงๆ โดยไม่ปรับแก้ จะคลาดเท่านี้",
        "en": "How far off the raw global CAMS forecast was, uncorrected.",
    },
    "acc_level": {"th": "ทายระดับสีถูก", "en": "Color level correct"},
    "acc_level_help": {
        "th": "สัดส่วนชั่วโมงที่ระดับสีของค่าพยากรณ์ตรงกับระดับสีของค่าจริง",
        "en": "Share of hours where the forecast's color level matched the measured level.",
    },
    "acc_hours": {"th": "จำนวนชั่วโมงที่เทียบได้", "en": "Hours compared"},
    "acc_better": {
        "th": "ค่าพยากรณ์ของโปรเจ็คนี้คลาดน้อยกว่า CAMS {pct:.0f}%",
        "en": "This project's forecast misses {pct:.0f}% less than CAMS.",
    },
    "acc_worse": {
        "th": "ช่วงนี้ค่าพยากรณ์คลาดมากกว่า CAMS {pct:.0f}% ระบบตรวจจับการเสื่อมของโมเดลจะใช้ข้อมูลนี้ตัดสินใจเทรนใหม่",
        "en": (
            "Lately the forecast misses {pct:.0f}% more than CAMS. The drift monitor uses this"
            " to decide whether to retrain."
        ),
    },
    "acc_chart_title": {
        "th": "ค่าที่เคยพยากรณ์ เทียบกับค่าที่วัดได้จริง",
        "en": "Past forecasts vs. what was measured",
    },
    "acc_none": {
        "th": "ยังไม่มีชั่วโมงที่เทียบได้ (ต้องรอให้ถึงเวลาที่พยากรณ์ไว้ก่อน)",
        "en": "No forecasts can be checked yet (their target hours have not arrived).",
    },
    "serving_fallback": {
        "th": (
            "**โมเดลที่ใช้อยู่ตอนนี้: สูตรสำรอง (CAMS + ค่าล่าสุด)** ระบบรายชั่วโมงยังไม่มีโมเดลที่เทรนแล้ว"
            " จึงใช้สูตรถ่วงน้ำหนักระหว่างค่าพยากรณ์ CAMS กับค่าที่วัดได้ล่าสุดไปก่อน"
        ),
        "en": (
            "**Model in use: fallback rule (CAMS + latest value).** The hourly job has no trained"
            " model yet, so it blends the CAMS forecast with the latest measurement."
        ),
    },
    "serving_model": {
        "th": (
            "**โมเดลที่ใช้อยู่ตอนนี้:** {name} เทรนเมื่อ {date} เลือกจากโมเดลหลายแบบ"
            " โดยดูว่าตัวไหนคลาดน้อยที่สุดในการทดสอบย้อนหลัง"
        ),
        "en": (
            "**Model in use:** {name}, trained {date}, picked from several candidates as the one"
            " with the smallest error in back-testing."
        ),
    },
    "demo_warning": {
        "th": (
            "**ข้อมูลจำลอง (Demo)** ไม่พบข้อมูลจริงจากระบบพยากรณ์รายชั่วโมง"
            " ตัวเลขและกราฟในหน้านี้สร้างขึ้นเพื่อสาธิตเท่านั้น ห้ามนำไปใช้ตัดสินใจ"
        ),
        "en": (
            "**Simulated demo data.** No live ledgers were found, so every number and chart"
            " on this page is generated for demonstration only. Do not use it for decisions."
        ),
    },
    "updated": {"th": "อัปเดตล่าสุด", "en": "Last updated"},
    "how_body": {
        "th": """
#### พยากรณ์อะไร
ค่า **PM2.5 รายชั่วโมงที่สถานีภาคพื้นของกรมควบคุมมลพิษวัดได้** (ใช้ค่ามัธยฐานของทุกสถานีในเมือง)
ล่วงหน้า **6 ชั่วโมง** และ **24 ชั่วโมง** ทุกชั่วโมง

#### ข้อมูลที่ใช้ (ฟรีทั้งหมด)
| ข้อมูล | ใช้ทำอะไร |
|---|---|
| ค่าตรวจวัดจากสถานี Air4Thai (กรมควบคุมมลพิษ) | เป็น "คำตอบ" ที่โมเดลเรียนรู้ และใช้วัดความแม่น |
| แบบจำลองคุณภาพอากาศโลก CAMS (ผ่าน Open-Meteo) | ค่าพยากรณ์ฝุ่นตั้งต้น ความหนาแน่นละอองลอย (AOD) ก๊าซ NO2/CO |
| พยากรณ์อากาศ (Open-Meteo) | ลม ความชื้น ฝน ความสูงชั้นบรรยากาศผสม ซึ่งกำหนดว่าฝุ่นจะสะสมหรือถูกพัดออก |
| จุดความร้อนจากดาวเทียม NASA FIRMS | จำนวนจุดเผาในรัศมี 50/100/200 กม. และจุดที่อยู่เหนือลม |
| ทิศทางมวลอากาศย้อนหลัง 48 ชม. | ตรวจว่าอากาศที่มาถึงเมืองผ่านพื้นที่เผาในเมียนมาร์หรือลาวมาหรือไม่ |
| วันหยุดและชั่วโมงเร่งด่วน | แทนปริมาณการจราจร |

ข้อมูลเหล่านี้ใช้เทรนโมเดลหลายแบบ (สมการถดถอย ridge, LightGBM และสูตรอ้างอิงแบบง่าย)
แล้วเลือกตัวที่คลาดน้อยที่สุดในการทดสอบย้อนหลังมาใช้งาน ใต้กราฟด้านบนบอกว่าตอนนี้ใช้ตัวไหน
ถ้าเขียนว่า "สูตรสำรอง" แปลว่าระบบยังไม่มีโมเดลที่เทรนแล้ว และพยากรณ์จาก CAMS กับค่าล่าสุดเท่านั้น

#### ขั้นตอนทุกชั่วโมง
1. GitHub Actions ดึงข้อมูลล่าสุดทั้งหมด เก็บลงฐานข้อมูล DuckDB
2. สร้างฟีเจอร์จากข้อมูลที่ **รู้แล้ว ณ เวลานั้นเท่านั้น** (ไม่แอบใช้ข้อมูลอนาคต)
3. โมเดลพยากรณ์ค่า +6 และ +24 ชม. พร้อมช่วงที่ค่าจริงน่าจะอยู่ ซึ่งคำนวณจากความคลาดที่เคยเกิดจริง
4. เมื่อถึงเวลาจริง นำค่าที่สถานีวัดได้มาเทียบกับค่าที่เคยพยากรณ์
5. ถ้าความแม่นลดลงต่อเนื่อง ระบบจะสั่งเทรนโมเดลใหม่ และเตือนเมื่อค่าฝุ่นเกินเกณฑ์

#### ข้อจำกัดที่ควรรู้
- ค่าเฉลี่ยของทั้งเมือง ไม่ใช่ค่าที่หน้าบ้านคุณ แต่ละย่านอาจต่างกันมาก
- ช่วงเผาหนักที่ค่าสูงกว่าที่โมเดลเคยเห็น โมเดลอาจพยากรณ์ต่ำกว่าจริง ให้ดูขอบบนของช่วงประกอบ
- เป็นโปรเจ็คสาธิตด้าน MLOps ไม่ใช่ประกาศทางการ ให้ยึดประกาศของกรมควบคุมมลพิษและหน่วยงานสาธารณสุขเป็นหลัก
""",
        "en": """
#### What is forecast
The **hourly PM2.5 measured by Pollution Control Department ground stations** (median of
all stations in the city), **6 hours** and **24 hours** ahead, every hour.

#### Data used (all free)
| Data | Role |
|---|---|
| Air4Thai station measurements (PCD) | The "answer" the model learns, and the yardstick for accuracy |
| CAMS global air-quality model (via Open-Meteo) | Starting forecast, aerosol optical depth (AOD), NO2/CO gases |
| Weather forecast (Open-Meteo) | Wind, humidity, rain and mixing height, which decide whether dust builds up or blows away |
| NASA FIRMS satellite fire hotspots | Fires within 50/100/200 km, and fires upwind |
| 48 h back-trajectory of the air | Whether the air reaching the city passed over burning areas in Myanmar or Laos |
| Holidays and rush hours | A stand-in for traffic volume |

This data trains several candidates (ridge regression, LightGBM and simple reference
rules); the one with the smallest back-testing error goes live. The note under the chart
names it. "Fallback rule" means no trained model is available yet and the forecast comes
from CAMS and the latest measurement only.

#### Every hour
1. GitHub Actions pulls the latest data into a DuckDB database.
2. Features are built only from data **already known at that hour** (no peeking at the future).
3. The model forecasts +6 h and +24 h with a likely range sized from its past errors.
4. When the hour arrives, the station measurement is compared with the forecast.
5. If accuracy keeps dropping, retraining is triggered; alerts fire when PM2.5 crosses thresholds.

#### Limits to keep in mind
- This is a city-wide value, not your street. Neighborhoods can differ a lot.
- In extreme burning episodes above anything seen in training, the model may under-forecast:
  watch the top of the range.
- This is an MLOps demonstration, not an official advisory. Follow the PCD and public-health
  authorities.
""",
    },
    "ops_intro": {
        "th": "ส่วนนี้สำหรับผู้ดูแลระบบ: สถานะการตรวจจับ drift, เหตุการณ์แจ้งเตือน และโควตา API",
        "en": "For operators: drift detection status, alert episodes and API quota.",
    },
}


def tr(key: str, lang: str = "th", **fmt: Any) -> str:
    """Return the copy for ``key`` in ``lang`` (falls back to English), formatted with ``fmt``."""
    entry = TEXT[key]
    text = entry.get(lang) or entry["en"]
    return text.format(**fmt) if fmt else text


def classify_pm25(value: float | None) -> dict[str, Any] | None:
    """Return the Thai PCD level dict for a PM2.5 value (µg/m³), or ``None`` if missing."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    for level in PM25_LEVELS:
        if v <= level["max"]:
            return level
    return PM25_LEVELS[-1]


__all__ = ["LANGUAGES", "PM25_LEVELS", "TEXT", "classify_pm25", "tr"]
