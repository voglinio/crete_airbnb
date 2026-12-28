"""All the settings of the study.

To repeat the study in another place, change this file and the data files.
"""

# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------
# Raw data (you provide these)
LISTINGS = "data/listings.csv.gz"  # Inside Airbnb, detailed listings file
REVIEWS = "data/reviews.csv.gz"  # Inside Airbnb, detailed reviews file
SHORELINE = "data/crete_shoreline_osm.gpkg"  # land polygons from OpenStreetMap

# Prepared data (made by steps 1, 2 and 3)
LANGUAGES = "data/review_languages.csv.gz"
STARS = "data/review_stars.csv.gz"
DISTANCES = "data/distances.csv"
MODEL_DIR = "data/sentiment_model"

# Results
RESULTS = "results"

# ----------------------------------------------------------------------
# Place
# ----------------------------------------------------------------------
MAP_PROJECTION = 32635  # EPSG code of a map in metres (UTM zone 35N for Crete)

# The municipalities in each regional unit, spelled as in the listings file.
# Amari (29 listings) is not listed, so it is left out of the regional results.
REGIONS = {
    "Chania": [
        "Χανίων",
        "Αποκορώνου",
        "Κισσάμου",
        "Πλατανιά",
        "Καντάνου - Σέλινου",
        "Σφακίων",
        "Γαύδου",
    ],
    "Rethymno": [
        "Ρεθύμνης",
        "Αγίου Βασιλείου",
        "Μυλοποτάμου",
        "Ανωγείων",
    ],
    "Heraklion": [
        "Ηρακλείου",
        "Χερσονήσου",
        "Μαλεβιζίου",
        "Φαιστού",
        "Αρχανών - Αστερουσίων",
        "Βιάννου",
        "Γόρτυνας",
        "Μινώα Πεδιάδας",
    ],
    "Lasithi": [
        "Αγίου Νικολάου",
        "Ιεράπετρας",
        "Σητείας",
        "Οροπεδίου Λασιθίου",
    ],
}

# Towns written on the map: name -> (longitude, latitude)
MAP_LABELS = {
    "Chania": (24.0178, 35.5170),
    "Rethymno": (24.4747, 35.3710),
    "Heraklion": (25.1330, 35.3420),
    "Agios Nikolaos": (25.7170, 35.1910),
}

# ----------------------------------------------------------------------
# Which listings are kept
# ----------------------------------------------------------------------
REVIEW_LANGUAGES = ["en", "nl", "de", "fr", "es", "it"]  # read by the sentiment model
MIN_REVIEWS = 3
MAX_NIGHTS = 14
MAX_PRICE = 3000

# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
N_NEIGHBOURS = 10  # nearest listings that count as neighbours
MIN_AREA_SIZE = 60  # municipalities with fewer listings are merged into one group
LATE_CHECKIN = "2026-11-01"  # used in two robustness checks

MAIN_SPLIT = 20261223  # random seed of the split used in Tables 3 and 4
REPEATED_SPLITS = range(1, 21)  # random seeds of the 20 repeated splits
SHARE_OF_NEW_LISTINGS = 0.2  # share held back in each split
