import os
import urllib.request

url = "https://raw.githubusercontent.com/salsmardhiyah/EcommerceShippingData/main/E-Commerce%20Shipping%20Data-Train.csv"
target_dir = os.path.join(os.path.dirname(__file__), "data")
target_path = os.path.join(target_dir, "shipping_data.csv")

# Ensure directory exists
os.makedirs(target_dir, exist_ok=True)

print(f"Downloading from {url}...")
try:
    # Use Request with a User-Agent to avoid blocking
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response:
        with open(target_path, 'wb') as out_file:
            out_file.write(response.read())
    print(f"Successfully downloaded to {target_path}")
    print(f"File size: {os.path.getsize(target_path)} bytes")
except Exception as e:
    print(f"Failed to download: {e}")
