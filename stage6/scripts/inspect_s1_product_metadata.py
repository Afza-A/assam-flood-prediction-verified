
import os
import requests
from dotenv import load_dotenv

load_dotenv(".env", override=True)

client_id = os.getenv("COPERNICUS_CLIENT_ID")
client_secret = os.getenv("COPERNICUS_CLIENT_SECRET")

if not client_id or not client_secret:
    raise SystemExit("Copernicus credentials missing.")

token_url = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)

auth = requests.post(
    token_url,
    data={
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret
    },
    timeout=30
)
auth.raise_for_status()
token = auth.json()["access_token"]

headers = {"Authorization": f"Bearer {token}"}

catalog_url = "https://sh.dataspace.copernicus.eu/catalog/v1/search"

body = {
    "bbox": [92.675, 26.335, 92.685, 26.345],
    "datetime": "2021-06-21T00:00:00Z/2021-07-04T00:00:00Z",
    "collections": ["sentinel-1-grd"],
    "limit": 100
}

response = requests.post(
    catalog_url,
    headers=headers,
    json=body,
    timeout=60
)
response.raise_for_status()

features = response.json().get("features", [])

target_dates = ("2021-06-21", "2021-07-03")

for feature in features:
    props = feature.get("properties", {})
    date = props.get("datetime", "")

    if any(date.startswith(d) for d in target_dates):
        print("\n" + "=" * 70)
        print("PRODUCT:", feature.get("id"))
        print("ALL AVAILABLE PROPERTIES:")

        for key, value in sorted(props.items()):
            print(f"{key}: {value}")

print("\nMetadata inspection completed.")
