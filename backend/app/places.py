"""Where the region of a cloud is, in words (Phase 566): "Iowa, USA" for
us-central1-a. Pure. What is not listed keeps its code: Shadeform's say the
city themselves ("hyperstack:montreal-canada-2")."""

from .lambda_api import REGION_NAMES
from .providers.gcp_catalog import zone_to_region

# From https://cloud.google.com/compute/docs/regions-zones, read on 2026-12-30.
GOOGLE_REGIONS = {
    "africa-south1": "Johannesburg, South Africa",
    "asia-east1": "Taiwan",
    "asia-east2": "Hong Kong",
    "asia-northeast1": "Tokyo, Japan",
    "asia-northeast2": "Osaka, Japan",
    "asia-northeast3": "Seoul, South Korea",
    "asia-south1": "Mumbai, India",
    "asia-south2": "Delhi, India",
    "asia-southeast1": "Singapore",
    "asia-southeast2": "Jakarta, Indonesia",
    "asia-southeast3": "Bangkok, Thailand",
    "australia-southeast1": "Sydney, Australia",
    "australia-southeast2": "Melbourne, Australia",
    "europe-central2": "Warsaw, Poland",
    "europe-north1": "Finland",
    "europe-north2": "Stockholm, Sweden",
    "europe-southwest1": "Madrid, Spain",
    "europe-west1": "Belgium",
    "europe-west10": "Berlin, Germany",
    "europe-west12": "Turin, Italy",
    "europe-west2": "London, England",
    "europe-west3": "Frankfurt, Germany",
    "europe-west4": "Netherlands",
    "europe-west6": "Zurich, Switzerland",
    "europe-west8": "Milan, Italy",
    "europe-west9": "Paris, France",
    "me-central1": "Doha, Qatar",
    "me-central2": "Dammam, Saudi Arabia",
    "me-west1": "Tel Aviv, Israel",
    "northamerica-northeast1": "Montreal, Canada",
    "northamerica-northeast2": "Toronto, Canada",
    "northamerica-south1": "Queretaro, Mexico",
    "southamerica-east1": "Sao Paulo, Brazil",
    "southamerica-west1": "Santiago, Chile",
    "us-central1": "Iowa, USA",
    "us-east1": "South Carolina, USA",
    "us-east4": "Virginia, USA",
    "us-east5": "Ohio, USA",
    "us-south1": "Texas, USA",
    "us-west1": "Oregon, USA",
    "us-west2": "Los Angeles, USA",
    "us-west3": "Utah, USA",
    "us-west4": "Nevada, USA",
}

# Lambda's "us-east-1" and Google's "us-east1" are never the same word.
PLACES = {**REGION_NAMES, **GOOGLE_REGIONS}


def region_place(code: str) -> str:
    """The place alone, or the code when nobody here knows it."""
    return PLACES.get(code) or PLACES.get(zone_to_region(code), code)


def with_place(code: str) -> str:
    """"Iowa, USA (us-central1-a)", as the pages say it."""
    said = region_place(code)
    return code if said == code else f"{said} ({code})"
