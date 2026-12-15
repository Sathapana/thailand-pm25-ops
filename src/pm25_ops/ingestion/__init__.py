"""Data ingestion clients and Pandera schema contracts for pm25_ops."""

from pm25_ops.ingestion.open_meteo import (
    AIR_QUALITY_URL,
    AIR_QUALITY_VARIABLES,
    DEFAULT_CITIES,
    ERA5_ARCHIVE_URL,
    HISTORICAL_FORECAST_URL,
    WEATHER_FORECAST_URL,
    WEATHER_VARIABLES,
    BackfillResult,
    OpenMeteoClient,
    build_quarterly_chunks,
    load_city_coordinates,
)

__all__ = [
    "AIR_QUALITY_URL",
    "WEATHER_FORECAST_URL",
    "HISTORICAL_FORECAST_URL",
    "ERA5_ARCHIVE_URL",
    "DEFAULT_CITIES",
    "AIR_QUALITY_VARIABLES",
    "WEATHER_VARIABLES",
    "BackfillResult",
    "OpenMeteoClient",
    "build_quarterly_chunks",
    "load_city_coordinates",
]

try:
    from pm25_ops.ingestion.schemas import (
        DEFAULT_MAX_NULL_RATE as DEFAULT_MAX_NULL_RATE,
    )
    from pm25_ops.ingestion.schemas import (
        KEY_COLUMNS as KEY_COLUMNS,
    )
    from pm25_ops.ingestion.schemas import (
        VALID_HORIZONS as VALID_HORIZONS,
    )
    from pm25_ops.ingestion.schemas import (
        ActualSchema as ActualSchema,
    )
    from pm25_ops.ingestion.schemas import (
        AirQualitySchema as AirQualitySchema,
    )
    from pm25_ops.ingestion.schemas import (
        PredictionSchema as PredictionSchema,
    )
    from pm25_ops.ingestion.schemas import (
        WeatherSchema as WeatherSchema,
    )
    from pm25_ops.ingestion.schemas import (
        coerce_air4thai_sentinel as coerce_air4thai_sentinel,
    )

    __all__.extend(
        [
            "KEY_COLUMNS",
            "VALID_HORIZONS",
            "DEFAULT_MAX_NULL_RATE",
            "AirQualitySchema",
            "WeatherSchema",
            "PredictionSchema",
            "ActualSchema",
            "coerce_air4thai_sentinel",
        ]
    )
except ImportError:  # pragma: no cover - pandera optional in minimal test envs
    pass
