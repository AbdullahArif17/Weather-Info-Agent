import os
import requests
from agents import function_tool
from dotenv import load_dotenv
from agents import Agent, Runner, ModelSettings, set_tracing_disabled
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel
import os
from dotenv import load_dotenv

load_dotenv(override=True)
set_tracing_disabled(True)
API_KEY = os.getenv("Weather_API")  
gemini_api_key = os.getenv("GEMINI_API_KEY")
gemini_base_path = os.getenv("GEMINI_BASE_PATH")
gemini_model_name = os.getenv("GEMINI_MODEL_NAME")

@function_tool
def get_weather(city: str) -> str:
    """
    Fetches the current temperature for a given city using WeatherAPI.com.
    Returns a string with temperature in °C.
    """
    base_url = "http://api.weatherapi.com/v1/current.json"
    params = {"key": API_KEY, "q": city}
    try:
        resp = requests.get(base_url, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        temp_c = data["current"]["temp_c"]
        condition = data["current"]["condition"]["text"]
        location = data["location"]["name"]
        return f"The current temperature in {location} is {temp_c}°C, {condition}."
    except Exception as e:
        return f"Sorry, couldn't fetch weather for {city}: {e}"


client = AsyncOpenAI(api_key=gemini_api_key, base_url=gemini_base_path)

model = OpenAIChatCompletionsModel(
    openai_client=client,
    model=gemini_model_name
)

weather_agent = Agent(
    name="WeatherAgent",
    instructions=(
        "You are a helpful assistant. When the user asks about the weather "
        "in a city, use the get_weather tool. Give detailed answers"
    ),
    model=model,
    tools=[get_weather],
    model_settings=ModelSettings(tool_choice="required")
)


def ask_weather(question: str):
    result = Runner.run_sync(weather_agent, question)
    print(f"Q: {question}\nA: {result.final_output}\n")

if __name__ == "__main__":
    cities = [
        "What's the weather in Karachi?",
        "How's the weather today in London?",
        "Can you tell me the current temperature in New York?"
    ]
    for q in cities:
        ask_weather(q)
