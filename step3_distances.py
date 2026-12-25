"""Step 3. Measure the straight-line distance from each listing to the coast.

Input:  data/listings.csv.gz and the shoreline file
Output: data/distances.csv (id, x, y in metres, km to the coast)
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import config


def load_coast_segments():
    """Load the shoreline and break it into short straight segments."""
    land = gpd.read_file(config.SHORELINE).to_crs(config.MAP_PROJECTION)
    coast = shapely.union_all(land.geometry.boundary.values)

    segments = []
    for line in shapely.get_parts(coast):
        points = np.array(line.coords)
        pairs = np.stack([points[:-1], points[1:]], axis=1)  # each point with the next one
        segments.append(shapely.linestrings(pairs))
    return np.concatenate(segments)


def main():
    listings = pd.read_csv(config.LISTINGS, usecols=["id", "latitude", "longitude"])

    # From degrees to metres on the map.
    points = gpd.GeoSeries(
        gpd.points_from_xy(listings["longitude"], listings["latitude"]), crs=4326
    ).to_crs(config.MAP_PROJECTION)
    listings["x"] = points.x.values
    listings["y"] = points.y.values

    # The search tree finds the nearest segment without measuring all of them.
    tree = shapely.STRtree(load_coast_segments())
    (listing_number, _), metres = tree.query_nearest(
        points.values, return_distance=True, all_matches=False
    )
    listings.loc[listing_number, "km"] = metres / 1000

    listings[["id", "x", "y", "km"]].to_csv(config.DISTANCES, index=False)
    print("Distance to the coast (km):")
    print(listings["km"].describe())


if __name__ == "__main__":
    main()
