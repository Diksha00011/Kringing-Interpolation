import pandas as pd
import geopandas as gpd
import numpy as np
from pykrige.ok import OrdinaryKriging
import rasterio
from rasterio.transform import from_origin
import matplotlib.pyplot as plt

# === USER INPUTS ===
csv_file = r"C:\Users\User\Desktop\Environmental Vulnerability Assessment\Vembanad\Rainfall Data\Day1\Practice_2_compiled_Table.csv"
latitude_col = "Latitude"
longitude_col = "Longitude"
parameter_col = "1995"

extent_shapefile = r"C:\Users\User\Desktop\EGY_shp\goa.shp"

pixel_size_meters = 100
output_tiff = "kriging_1995_output.tif"

# === READ POINT DATA ===
try:
    df = pd.read_csv(csv_file, encoding='utf-8')
except UnicodeDecodeError:
    print("UTF-8 failed. Trying ISO-8859-1...")
    df = pd.read_csv(csv_file, encoding='ISO-8859-1')

# Check z-values
if parameter_col not in df.columns:
    raise ValueError(f"Column '{parameter_col}' not found in CSV!")

print("Unique values in input parameter column:")
print(np.unique(df[parameter_col]))

# === CREATE POINT GeoDataFrame ===
gdf_points = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df[longitude_col], df[latitude_col]),
    crs="EPSG:4326"
)

# === READ EXTENT SHAPEFILE ===
gdf_extent = gpd.read_file(extent_shapefile)

# === PROJECT TO COMMON UTM CRS ===
utm_crs = gdf_extent.estimate_utm_crs()
gdf_extent = gdf_extent.to_crs(utm_crs)
gdf_points = gdf_points.to_crs(utm_crs)

# === PLOT INPUT CHECK (optional) ===
# gdf_extent.boundary.plot()
# gdf_points.plot(ax=plt.gca(), color='red')
# plt.title("Check spatial distribution of input points")
# plt.show()

# === CREATE GRID FOR INTERPOLATION ===
minx, miny, maxx, maxy = gdf_extent.total_bounds
gridx = np.arange(minx, maxx, pixel_size_meters)
gridy = np.arange(miny, maxy, pixel_size_meters)

# === EXTRACT x, y, z VALUES ===
x = gdf_points.geometry.x.values
y = gdf_points.geometry.y.values
z = gdf_points[parameter_col].values

# === PERFORM ORDINARY KRIGING ===
OK = OrdinaryKriging(
    x, y, z,
    variogram_model='spherical',  # Try 'exponential' or 'gaussian' too
    verbose=False,
    enable_plotting=False
)

zgrid, ss = OK.execute("grid", gridx, gridy)

# === SAVE OUTPUT RASTER ===
transform = from_origin(minx, maxy, pixel_size_meters, pixel_size_meters)

with rasterio.open(
    output_tiff,
    'w',
    driver='GTiff',
    height=zgrid.shape[0],
    width=zgrid.shape[1],
    count=1,
    dtype=zgrid.dtype,
    crs=utm_crs,
    transform=transform
) as dst:
    dst.write(zgrid, 1)  # No vertical flip

print(f"Kriging completed successfully.\nOutput saved to: {output_tiff}")
