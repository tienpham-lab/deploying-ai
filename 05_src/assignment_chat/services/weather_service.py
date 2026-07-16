"""
weather_service.py
------------------
Service 1: API Call — Open-Meteo (free, no API key required)
Returns current weather + climate context for any city.
"""

import requests

# Geocoding API (also Open-Meteo, free)
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "icy fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "heavy thunderstorm with hail",
}


def get_coordinates(city: str) -> dict | None:
    """Geocode a city name to lat/lon using Open-Meteo Geocoding API."""
    try:
        response = requests.get(GEO_URL, params={"name": city, "count": 1, "language": "en", "format": "json"}, timeout=10)
        data = response.json()
        if "results" in data and data["results"]:
            result = data["results"][0]
            return {
                "name": result.get("name", city),
                "country": result.get("country", ""),
                "lat": result["latitude"],
                "lon": result["longitude"],
                "timezone": result.get("timezone", "UTC"),
            }
    except Exception:
        pass
    return None


def get_weather(city: str) -> str:
    """
    Fetch current weather for a city and return a natural language summary
    with climate context. Transforms raw API data — not verbatim output.
    """
    # Step 1: Geocode
    location = get_coordinates(city)
    if not location:
        return f"I couldn't find weather data for **{city}**. Please check the city name and try again."

    # Step 2: Fetch weather
    try:
        params = {
            "latitude": location["lat"],
            "longitude": location["lon"],
            "current": [
                "temperature_2m", "relative_humidity_2m", "apparent_temperature",
                "weather_code", "wind_speed_10m", "precipitation"
            ],
            "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
            "timezone": location["timezone"],
            "forecast_days": 3,
        }
        response = requests.get(WEATHER_URL, params=params, timeout=10)
        data = response.json()
    except Exception as e:
        return f"I had trouble retrieving weather data right now. Please try again shortly."

    current = data.get("current", {})
    daily = data.get("daily", {})

    temp = current.get("temperature_2m", "N/A")
    feels_like = current.get("apparent_temperature", "N/A")
    humidity = current.get("relative_humidity_2m", "N/A")
    wind = current.get("wind_speed_10m", "N/A")
    precip = current.get("precipitation", 0)
    wmo = current.get("weather_code", 0)
    condition = WMO_CODES.get(wmo, "unknown conditions")

    # Daily forecast
    forecast_lines = []
    dates = daily.get("time", [])
    max_temps = daily.get("temperature_2m_max", [])
    min_temps = daily.get("temperature_2m_min", [])
    precip_sums = daily.get("precipitation_sum", [])

    for i in range(min(3, len(dates))):
        label = "Today" if i == 0 else ("Tomorrow" if i == 1 else dates[i])
        forecast_lines.append(
            f"  • **{label}**: {min_temps[i]}–{max_temps[i]}°C, precipitation {precip_sums[i]} mm"
        )

    forecast_text = "\n".join(forecast_lines) if forecast_lines else "No forecast available."

    # Climate context based on temperature
    climate_note = ""
    if isinstance(temp, (int, float)):
        if temp >= 35:
            climate_note = "\n\n🌡️ **Climate note:** Temperatures above 35°C are associated with heat stress risks. Climate change is increasing the frequency and severity of extreme heat events globally, with tropical regions like Southeast Asia among the most affected."
        elif temp <= 0:
            climate_note = "\n\n❄️ **Climate note:** While cold weather remains common, climate change is shifting temperature patterns — winters are warming faster than summers in many regions, affecting ecosystems and agriculture."
        elif precip and precip > 10:
            climate_note = "\n\n🌧️ **Climate note:** Heavy precipitation events are becoming more intense as a warmer atmosphere holds more moisture. This increases flood risk in low-lying delta regions and urban areas with poor drainage."

    summary = f"""🌍 **Current Weather — {location['name']}, {location['country']}**

**Conditions:** {condition.capitalize()}
**Temperature:** {temp}°C (feels like {feels_like}°C)
**Humidity:** {humidity}%
**Wind speed:** {wind} km/h
**Precipitation (last hour):** {precip} mm

📅 **3-Day Outlook:**
{forecast_text}{climate_note}"""

    return summary
