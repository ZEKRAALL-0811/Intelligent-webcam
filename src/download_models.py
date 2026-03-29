import os
import urllib.request
import logging

try:
    from src import config
except ImportError:
    import config

def download_file(url, destination):
    """Downloads a file from a URL to a destination path."""
    if os.path.exists(destination):
        logging.info(f"File already exists: {destination}")
        return True
    
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    
    try:
        logging.info(f"Downloading {url} to {destination}...")
        urllib.request.urlretrieve(url, destination)
        logging.info("Download complete.")
        return True
    except Exception as e:
        logging.error(f"Failed to download file: {e}")
        return False

def check_and_download_models():
    """Checks for required AI models and downloads them if missing."""
    models = [
        (config.LANDMARKER_MODEL_URL, config.LANDMARKER_MODEL_PATH)
    ]
    
    all_success = True
    for url, path in models:
        if not download_file(url, path):
            all_success = False
            
    return all_success

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    check_and_download_models()
