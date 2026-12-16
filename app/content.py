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

# Cities in dropdown order: Bangkok, then north to south. An unknown ID falls back to
# its title-cased form and sorts last.
CITY_NAMES: dict[str, dict[str, str]] = {
    "bangkok": {"th": "กรุงเทพฯ", "en": "Bangkok"},
    "chiang_mai": {"th": "เชียงใหม่", "en": "Chiang Mai"},
    "chiang_rai": {"th": "เชียงราย", "en": "Chiang Rai"},
    "nan": {"th": "น่าน", "en": "Nan"},
    "khon_kaen": {"th": "ขอนแก่น", "en": "Khon Kaen"},
    "rayong": {"th": "ระยอง", "en": "Rayong"},
    "hat_yai": {"th": "หาดใหญ่", "en": "Hat Yai"},
}


def city_name(city_id: str, lang: str = "en") -> str:
    """Display name of a city in ``lang``."""
    names = CITY_NAMES.get(city_id)
    return names[lang] if names else city_id.replace("_", " ").title()


def order_cities(city_ids: list[str] | set[str]) -> list[str]:
    """Known cities in ``CITY_NAMES`` order, then unknown ones alphabetically."""
    known = [c for c in CITY_NAMES if c in city_ids]
    return known + sorted(set(city_ids) - set(known))


TEXT: dict[str, dict[str, str]] = {
    "page_title": {
        "th": "พยากรณ์ฝุ่น PM2.5 รายชั่วโมง เมืองหลักทั่วไทย",
        "en": "Hourly PM2.5 Forecast for Thai Cities",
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
    # ---- Explainability -----------------------------------------------------------------
    "tab_why": {"th": "ทำไมถึงทำนายแบบนี้", "en": "Why this forecast?"},
    "tab_source": {"th": "ค่าฝุ่นมาจากไหน", "en": "Where the numbers come from"},
    "why_intro": {
        "th": (
            "กราฟนี้แยกค่าพยากรณ์ล่าสุดออกเป็นส่วน ๆ เริ่มจาก**ค่าตั้งต้น** (สีเทา: ค่าที่โมเดลคาดในสภาพทั่วไป"
            "ของช่วงที่มันเรียนรู้) แล้วแต่ละกลุ่มปัจจัย**ดันค่าขึ้น** (สีส้ม) หรือ**กดค่าลง** (สีเขียว)"
            " จนได้ค่าพยากรณ์ (สีน้ำเงิน) ผลรวมของทุกส่วนเท่ากับค่าพยากรณ์พอดี"
        ),
        "en": (
            "This chart breaks the latest forecast into parts. It starts from a **baseline** (gray: what"
            " the model expects under typical conditions of its training period); each group of inputs"
            " then **pushes it up** (orange) or **down** (green) to the forecast (blue). The parts add up"
            " to the forecast exactly."
        ),
    },
    "why_headline": {
        "th": "ค่าพยากรณ์ {value:.0f} µg/m³ สำหรับ {time} ({lead})",
        "en": "Forecast of {value:.0f} µg/m³ for {time} ({lead})",
    },
    "why_baseline": {"th": "ค่าตั้งต้น", "en": "Baseline"},
    "why_forecast": {"th": "ค่าพยากรณ์", "en": "Forecast"},
    "why_clip": {"th": "ปรับไม่ให้ติดลบ", "en": "Floor at zero"},
    "why_up": {"th": "ดันค่าขึ้น", "en": "raises the forecast by"},
    "why_down": {"th": "กดค่าลง", "en": "lowers the forecast by"},
    "why_sentence": {
        "th": "**{group}** {direction} **{amount:+.1f}** µg/m³{detail}",
        "en": "**{group}**: {direction} **{amount:+.1f}** µg/m³{detail}",
    },
    "why_detail": {"th": " — สำคัญที่สุดคือ {features}", "en": " — mostly {features}"},
    "why_summary_line": {
        "th": "ปัจจัยหลักของค่าพยากรณ์ +{h} ชม.: {items} (ดูรายละเอียดในแท็บ \"ทำไมถึงทำนายแบบนี้\")",
        "en": "Main drivers of the +{h}h forecast: {items} (details in the \"Why this forecast?\" tab)",
    },
    "why_table_toggle": {"th": "ดูทุกปัจจัยแบบละเอียด", "en": "Show every input"},
    "why_col_input": {"th": "ปัจจัย", "en": "Input"},
    "why_col_value": {"th": "ค่าที่ใช้", "en": "Value used"},
    "why_col_effect": {"th": "ผลต่อค่าพยากรณ์ (µg/m³)", "en": "Effect on forecast (µg/m³)"},
    "why_col_group": {"th": "กลุ่ม", "en": "Group"},
    "why_imputed": {"th": "ไม่มีข้อมูล ใช้ค่ากลางแทน", "en": "missing, typical value used"},
    "why_caveat": {
        "th": (
            "ตัวเลขเหล่านี้บอกว่า**โมเดลใช้ข้อมูลอะไร**ในการทำนาย ไม่ได้พิสูจน์ว่าสิ่งนั้นเป็นต้นเหตุของฝุ่นโดยตรง"
            " เช่น \"ฤดูกาล\" สะท้อนรูปแบบที่ฝุ่นมักสูงในหน้าแล้ง ไม่ใช่ตัวปล่อยฝุ่นเอง"
        ),
        "en": (
            "These numbers show **what the model relied on**, not proof of what physically caused the"
            " dust. For example, \"season\" reflects that PM2.5 is usually higher in the dry season; it"
            " does not emit anything itself."
        ),
    },
    "why_model_ridge": {
        "th": "โมเดลเชิงเส้น (Ridge): แต่ละส่วน = น้ำหนักที่เรียนรู้ × (ค่าตอนนี้ − ค่าเฉลี่ยตอนเทรน) คำนวณได้ตรงตัว",
        "en": "Linear model (ridge): each part = learned weight × (current value − training average), exact.",
    },
    "why_model_lightgbm": {
        "th": "โมเดล LightGBM: แต่ละส่วนคือค่า SHAP ที่ LightGBM คำนวณเอง (TreeSHAP) ผลรวมตรงกับค่าพยากรณ์",
        "en": "LightGBM model: each part is the SHAP value computed by LightGBM itself (TreeSHAP); they sum to the forecast.",
    },
    "why_model_hybrid": {
        "th": (
            "โมเดลผสม (Ridge + LightGBM): รวมผลจากสมการเชิงเส้นกับค่า SHAP ของต้นไม้ตัดสินใจที่ปรับแก้ส่วนต่าง"
            " ผลรวมทุกส่วนตรงกับค่าพยากรณ์พอดี"
        ),
        "en": (
            "Hybrid model (ridge + LightGBM): combines exact linear effects with scaled TreeSHAP"
            " residual corrections; every part sums to the forecast."
        ),
    },
    "why_model_column": {
        "th": "โมเดลนี้ใช้ค่าจากแหล่งเดียวตรง ๆ จึงอธิบายได้ด้วยค่านั้นค่าเดียว",
        "en": "This model passes one input straight through, so that input is the whole explanation.",
    },
    "why_model_fallback": {
        "th": (
            "ตอนนี้ใช้สูตรสำรอง: ถัวเฉลี่ยถ่วงน้ำหนักระหว่างค่าพยากรณ์ CAMS ค่าที่วัดได้ล่าสุด และค่าเฉลี่ย 24 ชม."
            " แต่ละส่วนคือ น้ำหนัก × ค่านั้น"
        ),
        "en": (
            "The fallback formula is serving: a fixed weighted mix of the CAMS forecast, the latest"
            " measurement and the 24-hour average. Each part is weight × value."
        ),
    },
    "why_none": {
        "th": "ยังไม่มีคำอธิบายของค่าพยากรณ์ล่าสุด (ระบบจะสร้างในการทำนายรอบถัดไป)",
        "en": "No explanation of the latest forecast yet (it is produced by the next hourly run).",
    },
    "src_measured_title": {"th": "ค่าที่วัดได้มาจากไหน", "en": "Where the measured value comes from"},
    "src_measured_body": {
        "th": (
            "ค่า **{value:.0f} µg/m³** เวลา {time} คือ**ค่ามัธยฐาน**ของสถานีตรวจวัดภาคพื้นดินของ"
            "กรมควบคุมมลพิษ (Air4Thai) ที่รายงานในชั่วโมงนั้น **{n} จาก {total} สถานี**"
            " ค่ามัธยฐานคือค่าตรงกลางเมื่อเรียงจากน้อยไปมาก จึงไม่ถูกดึงด้วยสถานีที่สูงหรือต่ำผิดปกติสถานีเดียว"
        ),
        "en": (
            "**{value:.0f} µg/m³** at {time} is the **median** of the Pollution Control Department's"
            " ground monitors (Air4Thai) that reported in that hour: **{n} of {total} stations**. The"
            " median is the middle value, so one unusually high or low station does not drag it."
        ),
    },
    "src_station_chart": {"th": "ค่าที่แต่ละสถานีวัดได้", "en": "Reading at each station"},
    "src_median": {"th": "ค่ามัธยฐาน", "en": "Median"},
    "src_not_reporting": {"th": "ไม่รายงานในชั่วโมงนี้: {names}", "en": "Not reporting this hour: {names}"},
    "src_no_stations": {
        "th": "ยังไม่มีข้อมูลรายสถานี (ระบบจะเพิ่มในการทำนายรอบถัดไป)",
        "en": "No per-station data yet (added by the next hourly run).",
    },
    "src_drivers_title": {"th": "อะไรกำลังทำให้ฝุ่นสูงหรือต่ำ", "en": "What is pushing PM2.5 up or down"},
    "src_drivers_intro": {
        "th": (
            "สภาพแวดล้อม ณ เวลาที่ออกค่าพยากรณ์ล่าสุด ({time}) จากข้อมูลจุดความร้อน NASA FIRMS,"
            " ทิศทางลม และแบบจำลอง CAMS แต่ละข้อบอกด้วยว่าโมเดลให้น้ำหนักกลุ่มนั้นเท่าไร"
        ),
        "en": (
            "Conditions when the latest forecast was issued ({time}), from NASA FIRMS hotspots, wind"
            " and the CAMS model. Each item also shows how much the model weighs that group."
        ),
    },
    "src_effect": {"th": "ผลในโมเดล: {amount:+.1f} µg/m³", "en": "Effect in model: {amount:+.1f} µg/m³"},
    "src_not_in_model": {
        "th": "โมเดลปัจจุบันยังไม่ได้ใช้ข้อมูลนี้ (เทรนก่อนมีข้อมูลพอ) แสดงไว้เป็นบริบท",
        "en": "Not used by the current model yet (trained before enough data existed); shown for context.",
    },
    "src_caveat": {
        "th": (
            "นี่เป็นตัวบ่งชี้ ไม่ใช่การวัดองค์ประกอบของฝุ่นโดยตรง การแยกแหล่งที่มาอย่างแม่นยำต้องใช้การวิเคราะห์"
            "ทางเคมีของตัวอย่างฝุ่น"
        ),
        "en": (
            "These are indicators, not a chemical measurement of what the dust is made of; exact"
            " source apportionment needs laboratory analysis of dust samples."
        ),
    },
    "ind_fires": {"th": "การเผาในรัศมี 200 กม. (24 ชม.)", "en": "Fires within 200 km (24 h)"},
    "ind_fires_value": {"th": "{n:,.0f} จุด · ต้นลม {up:,.0f} จุด", "en": "{n:,.0f} hotspots · {up:,.0f} upwind"},
    "ind_fires_high": {
        "th": "มีการเผามากรอบเมือง โดยเฉพาะจุดที่อยู่ต้นลมอาจพัดควันเข้ามา",
        "en": "Many fires around the city; upwind ones can carry smoke in.",
    },
    "ind_fires_low": {
        "th": "มีการเผาอยู่บ้างแต่ไม่มาก ยังไม่น่าเป็นแหล่งฝุ่นหลัก",
        "en": "Some fires, but not many; unlikely to be the main source.",
    },
    "ind_fires_none": {"th": "ไม่พบจุดเผาใกล้เมือง", "en": "No fires detected near the city."},
    "ind_airmass": {"th": "มวลอากาศเมื่อ 24 ชม. ก่อนมาจาก", "en": "Air 24 h ago came from"},
    "ind_airmass_value": {"th": "ทิศ{dir} ห่าง ~{km:,.0f} กม.", "en": "{dir}, ~{km:,.0f} km away"},
    "ind_airmass_fires": {
        "th": "ผ่านจุดความร้อน {n:,.0f} จุดตลอดเส้นทาง 48 ชม.",
        "en": "Passed {n:,.0f} hotspots along its 48 h path.",
    },
    "ind_airmass_calm": {
        "th": "ลมอ่อนมาก อากาศแทบไม่เคลื่อนที่ ฝุ่นในพื้นที่สะสมได้ง่าย",
        "en": "Very light wind: the air barely moved, so local dust builds up.",
    },
    "ind_mixing": {"th": "การระบายอากาศ", "en": "Ventilation"},
    "ind_mixing_value": {"th": "ชั้นผสมอากาศ {blh:,.0f} ม. · ลม {wind:.0f} กม./ชม.", "en": "Mixing height {blh:,.0f} m · wind {wind:.0f} km/h"},
    "ind_mixing_poor": {
        "th": "อากาศนิ่ง ชั้นอากาศต่ำ ฝุ่นถูกกักไว้ใกล้พื้น",
        "en": "Stagnant air under a low lid: dust stays trapped near the ground.",
    },
    "ind_mixing_good": {"th": "อากาศถ่ายเทได้ดี ช่วยเจือจางฝุ่น", "en": "Air is mixing well, which dilutes dust."},
    "ind_rain": {"th": "ฝน", "en": "Rain"},
    "ind_rain_value": {"th": "{mm:.1f} มม./ชม.", "en": "{mm:.1f} mm/h"},
    "ind_rain_wet": {"th": "ฝนช่วยชะล้างฝุ่นออกจากอากาศ", "en": "Rain washes dust out of the air."},
    "ind_rain_dry": {"th": "ไม่มีฝนช่วยชะล้างฝุ่น", "en": "No rain to wash dust out."},
    "ind_traffic": {"th": "การจราจรและการเผาไหม้ในเมือง", "en": "Traffic and urban combustion"},
    "ind_traffic_value": {"th": "NO₂ {no2:.0f} · CO {co:,.0f} µg/m³", "en": "NO₂ {no2:.0f} · CO {co:,.0f} µg/m³"},
    "ind_traffic_rush": {
        "th": "ช่วงเวลาที่ทำนายตรงกับชั่วโมงเร่งด่วนของวันทำงาน ไอเสียรถมักเพิ่มขึ้น",
        "en": "The forecast hour is a working-day rush hour, when traffic exhaust rises.",
    },
    "ind_traffic_calm": {
        "th": "ช่วงเวลาที่ทำนายไม่ใช่ชั่วโมงเร่งด่วน (NO₂/CO จาก CAMS เป็นตัวบ่งชี้การเผาไหม้)",
        "en": "The forecast hour is not a rush hour (CAMS NO₂/CO indicate combustion).",
    },
    "ind_regional": {"th": "ฝุ่นระดับภูมิภาค (ดาวเทียม/CAMS)", "en": "Regional haze (satellite-based CAMS)"},
    "ind_regional_value": {"th": "AOD {aod:.2f} · ฝุ่นทราย {dust:.0f} µg/m³", "en": "AOD {aod:.2f} · desert dust {dust:.0f} µg/m³"},
    "ind_regional_high": {
        "th": "ชั้นหมอกควันหนาทั้งภูมิภาค ฝุ่นไม่ได้มาจากในเมืองอย่างเดียว",
        "en": "A thick regional haze layer: not all of the dust is local.",
    },
    "ind_regional_low": {"th": "หมอกควันระดับภูมิภาคไม่หนา", "en": "Regional haze is light."},
}

# Driver groups of model inputs (keys match pm25_ops.modeling.explain.GROUP_KEYS).
GROUP_LABELS: dict[str, dict[str, str]] = {
    "recent_pm": {"th": "ฝุ่นที่วัดได้ช่วงที่ผ่านมา", "en": "Recent measurements"},
    "cams": {"th": "แบบจำลอง CAMS", "en": "CAMS model forecast"},
    "weather": {"th": "สภาพอากาศ (ลม ฝน ความชื้น ชั้นผสมอากาศ)", "en": "Weather (wind, rain, humidity, mixing)"},
    "fires": {"th": "การเผาและทิศทางมวลอากาศ", "en": "Fires and air-mass origin"},
    "composition": {"th": "หมอกควันและก๊าซจากการเผาไหม้ (CAMS)", "en": "Haze and combustion gases (CAMS)"},
    "time": {"th": "ฤดูกาล ช่วงเวลา และการจราจร", "en": "Season, time of day and traffic"},
    "other": {"th": "อื่น ๆ", "en": "Other"},
}

_FIXED_FEATURE_LABELS: dict[str, tuple[str, str, str]] = {
    # name: (th, en, unit)
    "pm2_5_current": ("ฝุ่นที่วัดได้ตอนออกพยากรณ์", "PM2.5 measured at issue time", "µg/m³"),
    "cams_pm2_5_forecast": ("ค่าพยากรณ์ CAMS ณ เวลาเป้าหมาย", "CAMS forecast for the target hour", "µg/m³"),
    "cams_anchor": ("ค่าพยากรณ์ CAMS (จุดเริ่มของโมเดล)", "CAMS forecast (model starting point)", "µg/m³"),
    "cams_pm2_5_current": ("ค่า CAMS ตอนออกพยากรณ์", "CAMS value at issue time", "µg/m³"),
    "station_cams_bias_current": ("ส่วนต่างสถานี − CAMS ตอนนี้", "Station minus CAMS now", "µg/m³"),
    "station_cams_bias_roll_mean_24h": ("ส่วนต่างสถานี − CAMS เฉลี่ย 24 ชม.", "Station minus CAMS, 24 h average", "µg/m³"),
    "regional_pm25_mean_t": ("ฝุ่นเฉลี่ยเมืองอื่นในภูมิภาค", "Regional PM2.5 average (other cities)", "µg/m³"),
    "regional_pm25_max_t": ("ฝุ่นสูงสุดเมืองอื่นในภูมิภาค", "Regional PM2.5 peak (other cities)", "µg/m³"),
    "pm25_diff_vs_regional_t": ("ส่วนต่างฝุ่นเมืองนี้กับภูมิภาค", "City minus regional PM2.5 average", "µg/m³"),
    "north_basin_pm25_t": ("ฝุ่นเฉลี่ยแอ่งภาคเหนือ", "Northern basin PM2.5 average", "µg/m³"),
    "north_basin_pm25_lag6": ("ฝุ่นแอ่งภาคเหนือเมื่อ 6 ชม. ก่อน", "Northern basin PM2.5, 6 h earlier", "µg/m³"),
    "regional_pm25_change_6h": ("การเปลี่ยนแปลงฝุ่นภูมิภาคใน 6 ชม.", "Regional PM2.5 6 h change", "µg/m³"),
    "temperature_2m": ("อุณหภูมิ", "Temperature", "°C"),
    "relative_humidity_2m": ("ความชื้นสัมพัทธ์", "Relative humidity", "%"),
    "precipitation": ("ปริมาณฝน", "Rain", "mm"),
    "wind_speed_10m": ("ความเร็วลม", "Wind speed", "km/h"),
    "wind_direction_10m": ("ทิศทางลม", "Wind direction", "°"),
    "wind_u": ("ลมแนวตะวันออก-ตะวันตก", "East-west wind", "km/h"),
    "wind_v": ("ลมแนวเหนือ-ใต้", "North-south wind", "km/h"),
    "boundary_layer_height": ("ความสูงชั้นผสมอากาศ", "Mixing layer height", "m"),
    "surface_pressure": ("ความกดอากาศ", "Surface pressure", "hPa"),
    "is_th_holiday": ("วันหยุดราชการ", "Public holiday", ""),
    "is_working_day_target": ("เป็นวันทำงาน", "Working day", ""),
    "is_rush_hour_target": ("ชั่วโมงเร่งด่วน", "Rush hour", ""),
    "cams_aod_current": ("ความหนาของหมอกควัน (AOD)", "Aerosol optical depth (haze)", ""),
    "cams_dust_current": ("ฝุ่นทราย (CAMS)", "Desert dust (CAMS)", "µg/m³"),
    "cams_no2_current": ("NO₂ (ไอเสีย/การเผาไหม้)", "NO₂ (exhaust/combustion)", "µg/m³"),
    "cams_co_current": ("CO (การเผาไหม้)", "CO (combustion)", "µg/m³"),
    "fire_frp_200km_24h": ("ความรุนแรงไฟในรัศมี 200 กม.", "Fire power within 200 km", "MW"),
    "fire_upwind_count_200km_24h": ("จุดความร้อนต้นลม 200 กม.", "Upwind hotspots within 200 km", ""),
    "fire_upwind_frp_200km_24h": ("ความรุนแรงไฟต้นลม 200 กม.", "Upwind fire power within 200 km", "MW"),
    "traj_dx_km_24h": ("มวลอากาศ 24 ชม. ก่อน (ตะวันออก +)", "Air 24 h ago, km east", "km"),
    "traj_dy_km_24h": ("มวลอากาศ 24 ชม. ก่อน (เหนือ +)", "Air 24 h ago, km north", "km"),
    "traj_fire_count_48h": ("จุดความร้อนตามเส้นทางมวลอากาศ 48 ชม.", "Hotspots along the 48 h air path", ""),
    "traj_fire_frp_48h": ("ความรุนแรงไฟตามเส้นทางมวลอากาศ", "Fire power along the air path", "MW"),
    "clip_at_zero": ("ปรับไม่ให้ติดลบ", "Floor at zero", "µg/m³"),
}
_CYCLES: dict[str, tuple[str, str]] = {
    "hour": ("ช่วงเวลาของวัน (เวลาเป้าหมาย)", "Time of day (target hour)"),
    "dow": ("วันในสัปดาห์", "Day of week"),
    "month": ("ฤดูกาล (เดือนของเวลาเป้าหมาย)", "Season (target month)"),
}


def feature_label(name: str, lang: str = "th") -> tuple[str, str]:
    """Plain-language name and unit of a model input, e.g. ``pm2_5_lag_24h``."""
    import re

    i = 0 if lang == "th" else 1
    if name in _FIXED_FEATURE_LABELS:
        entry = _FIXED_FEATURE_LABELS[name]
        return entry[i], entry[2]
    if m := re.fullmatch(r"pm2_5_lag_(\d+)h", name):
        h = int(m.group(1))
        return (f"ฝุ่นที่วัดได้เมื่อ {h} ชม. ก่อน", f"PM2.5 {h} h earlier")[i], "µg/m³"
    if m := re.fullmatch(r"pm2_5_roll_mean_(\d+)h", name):
        h = int(m.group(1))
        return (f"ฝุ่นเฉลี่ย {h} ชม. ล่าสุด", f"PM2.5 average, last {h} h")[i], "µg/m³"
    if m := re.fullmatch(r"pm2_5_roll_std_(\d+)h", name):
        h = int(m.group(1))
        return (f"ความผันผวนของฝุ่น {h} ชม.", f"PM2.5 variability, last {h} h")[i], "µg/m³"
    if m := re.fullmatch(r"fire_count_(\d+)km_24h", name):
        km = int(m.group(1))
        return (f"จุดความร้อนในรัศมี {km} กม. (24 ชม.)", f"Hotspots within {km} km (24 h)")[i], ""
    if m := re.fullmatch(r"(hour|dow|month)_bkk(?:_sin|_cos)?", name):
        return _CYCLES[m.group(1)][i], ""
    if name.startswith("city_is_"):
        cname = city_name(name[len("city_is_"):], lang)
        return (f"พื้นที่เมือง{cname}", f"City indicator: {cname}")[i], ""
    return name, ""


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


__all__ = [
    "CITY_NAMES",
    "GROUP_LABELS",
    "LANGUAGES",
    "PM25_LEVELS",
    "TEXT",
    "city_name",
    "classify_pm25",
    "feature_label",
    "order_cities",
    "tr",
]
