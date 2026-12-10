
import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY")

if not api_key:
    print("API KEY NOT FOUND. Check your .env file.")
else:
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    params = {
        "query": "COVID-19 vaccine",
        "languageCode": "en",
        "pageSize": 3,
        "key": api_key
    }

    try:
        response = requests.get(url, params=params, timeout=20)

        if response.status_code == 200:
            print("SUCCESS! Google Fact Check API is working.")
            data = response.json()
            print("Number of claims found:", len(data.get("claims", [])))
        else:
            print("API ERROR:", response.status_code)
            print(response.text)

    except requests.RequestException as e:
        print("CONNECTION ERROR:", e)
