"""
Automated Data Ingestion for Sentinel-2 Imagery.
Uses SentinelSat API to query and download satellite images based on geographic bounding box and date ranges.
"""

import os
import sys
import datetime
from pathlib import Path
from sentinelsat import SentinelAPI, read_geojson, geojson_to_wkt
import geojson

# Default Sentinel Hub (Copernicus) credentials (should be overridden by env vars)
COPERNICUS_USER = os.environ.get("COPERNICUS_USER", "guest")
COPERNICUS_PASS = os.environ.get("COPERNICUS_PASS", "guest")

class DataIngestor:
    def __init__(self, user=COPERNICUS_USER, password=COPERNICUS_PASS):
        """
        Initialize the SentinelAPI client.
        Note: Copernicus Open Access Hub migrated to Copernicus Data Space Ecosystem (CDSE).
        SentinelSat supports CDSE url.
        """
        # Using Copernicus Data Space Ecosystem url for SentinelSat
        url = 'https://catalogue.dataspace.copernicus.eu/odata/v1'
        try:
            self.api = SentinelAPI(user, password, url, show_progressbars=True)
            print("Successfully initialized Sentinel API client.")
        except Exception as e:
            print(f"Warning: Failed to initialize Sentinel API: {e}")
            self.api = None

    def search_images(self, 
                      bbox: list, 
                      start_date: str, 
                      end_date: str, 
                      max_cloud_cover: int = 20):
        """
        Search for Sentinel-2 images in a specific area and time frame.
        
        Args:
            bbox: List of [min_lon, min_lat, max_lon, max_lat]
            start_date: Start date string 'YYYYMMDD'
            end_date: End date string 'YYYYMMDD'
            max_cloud_cover: Maximum allowed cloud cover percentage (0-100)
            
        Returns:
            Dictionary of matching products
        """
        if self.api is None:
            raise RuntimeError("API client not initialized. Check credentials.")

        # Convert bounding box to GeoJSON Feature
        poly = geojson.Polygon([[
            (bbox[0], bbox[1]), 
            (bbox[2], bbox[1]), 
            (bbox[2], bbox[3]), 
            (bbox[0], bbox[3]), 
            (bbox[0], bbox[1])
        ]])
        
        footprint = geojson_to_wkt(poly)

        print(f"Searching Sentinel-2 between {start_date} and {end_date}...")
        
        products = self.api.query(
            footprint,
            date=(start_date, end_date),
            platformname='Sentinel-2',
            processinglevel='Level-2A', # Prefer atmospherically corrected data
            cloudcoverpercentage=(0, max_cloud_cover)
        )
        
        print(f"Found {len(products)} products matching criteria.")
        return products

    def download_image(self, product_id, download_dir="data/raw"):
        """
        Download a specific product by its ID.
        """
        if self.api is None:
            raise RuntimeError("API client not initialized. Check credentials.")

        os.makedirs(download_dir, exist_ok=True)
        
        print(f"Downloading product {product_id} to {download_dir}...")
        try:
            self.api.download(product_id, download_dir)
            print(f"Successfully downloaded {product_id}.")
            return True
        except Exception as e:
            print(f"Failed to download {product_id}: {e}")
            return False

def demo_search():
    """Run a demo search over a sample agricultural region (e.g., Punjab, India)"""
    ingestor = DataIngestor()
    
    # Bounding box roughly over Punjab [min_lon, min_lat, max_lon, max_lat]
    bbox_punjab = [74.5, 30.0, 75.5, 31.0]
    
    # Look for images in the last 30 days
    end = datetime.datetime.now()
    start = end - datetime.timedelta(days=30)
    
    date_format = "%Y%m%d"
    
    try:
        products = ingestor.search_images(
            bbox=bbox_punjab,
            start_date=start.strftime(date_format),
            end_date=end.strftime(date_format),
            max_cloud_cover=10 # Only very clear images
        )
        
        # Display top 3 results
        count = 0
        for pid, pinfo in products.items():
            if count >= 3: break
            print(f"\nProduct ID: {pid}")
            print(f"Title: {pinfo.get('title')}")
            print(f"Cloud Cover: {pinfo.get('cloudcoverpercentage')}%")
            print(f"Size: {pinfo.get('size')}")
            count += 1
            
    except Exception as e:
        print(f"Demo search failed: {e}")

if __name__ == "__main__":
    demo_search()
