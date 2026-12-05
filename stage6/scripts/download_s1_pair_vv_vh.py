
import os
import requests
from dotenv import load_dotenv

load_dotenv(".env", override=True)

CLIENT_ID = os.getenv("COPERNICUS_CLIENT_ID")
CLIENT_SECRET = os.getenv("COPERNICUS_CLIENT_SECRET")

if not CLIENT_ID or not CLIENT_SECRET:
    raise SystemExit("Copernicus credentials missing from .env")

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/"
    "auth/realms/CDSE/protocol/openid-connect/token"
)
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"

auth = requests.post(
    TOKEN_URL,
    data={
        "grant_type": "client_credentials",
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET
    },
    timeout=30
)
auth.raise_for_status()
token = auth.json()["access_token"]
print("Copernicus authentication successful.")

evalscript = """
//VERSION=3
function setup() {
    return {
        input: ["VV", "VH", "dataMask"],
        output: {
            bands: 3,
            sampleType: "FLOAT32"
        }
    };
}

function evaluatePixel(s) {
    let vv = s.VV > 0 ? 10 * Math.log10(s.VV) : -9999;
    let vh = s.VH > 0 ? 10 * Math.log10(s.VH) : -9999;
    return [vv, vh, s.dataMask];
}
"""

dates = [
    ("20210621", "2021-06-21T11:56:00Z", "2021-06-21T11:59:00Z"),
    ("20210703", "2021-07-03T11:56:00Z", "2021-07-03T11:59:00Z")
]

out_dir = os.path.join(
    "real_data", "sentinel1", "nagaon", "consistent_pair"
)
os.makedirs(out_dir, exist_ok=True)

for date, start, end in dates:
    print(f"\nProcessing {date}...")

    body = {
        "input": {
            "bounds": {
                "bbox": [92.675, 26.335, 92.685, 26.345],
                "properties": {
                    "crs": "http://www.opengis.net/def/crs/EPSG/0/4326"
                }
            },
            "data": [{
                "type": "sentinel-1-grd",
                "dataFilter": {
                    "timeRange": {"from": start, "to": end},
                    "acquisitionMode": "IW",
                    "polarization": "DV",
                    "orbitDirection": "ASCENDING"
                },
                "processing": {
                    "orthorectify": True,
                    "backCoeff": "GAMMA0_TERRAIN",
                    "demInstance": "COPERNICUS_30"
                }
            }]
        },
        "output": {
            "width": 100,
            "height": 100,
            "responses": [{
                "identifier": "default",
                "format": {"type": "image/tiff"}
            }]
        },
        "evalscript": evalscript
    }

    response = requests.post(
        PROCESS_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "image/tiff"
        },
        json=body,
        timeout=180
    )

    if response.status_code != 200:
        print("FAILED:", response.status_code)
        print(response.text[:1500])
        continue

    output_path = os.path.join(out_dir, f"s1_nagaon_{date}_vv_vh.tif")

    with open(output_path, "wb") as f:
        f.write(response.content)

    print("Saved:", output_path)
    print("Size:", round(len(response.content) / 1024, 2), "KB")

print("\nDownload process finished. Check each date's result above.")
