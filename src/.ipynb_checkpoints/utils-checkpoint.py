# import re
# import os
# import pandas as pd
# import multiprocessing
# from time import time as timer
# from tqdm import tqdm
# import numpy as np
# from pathlib import Path
# from functools import partial
# import requests
# import urllib

# def download_image(image_link, savefolder):
#     if(isinstance(image_link, str)):
#         filename = Path(image_link).name
#         image_save_path = os.path.join(savefolder, filename)
#         if(not os.path.exists(image_save_path)):
#             try:
#                 urllib.request.urlretrieve(image_link, image_save_path)    
#             except Exception as ex:
#                 print('Warning: Not able to download - {}\n{}'.format(image_link, ex))
#         else:
#             return
#     return

# def download_images(image_links, download_folder):
#     if not os.path.exists(download_folder):
#         os.makedirs(download_folder)
#     results = []
#     download_image_partial = partial(download_image, savefolder=download_folder)
#     with multiprocessing.Pool(100) as pool:
#         for result in tqdm(pool.imap(download_image_partial, image_links), total=len(image_links)):
#             results.append(result)
#         pool.close()
#         pool.join()
"""
Image Download Utilities
Enhanced version with robust error handling, retry logic, and progress tracking
"""

import os
import multiprocessing
from time import time, sleep
from tqdm import tqdm
from pathlib import Path
from functools import partial
import urllib.request
import urllib.error
import socket
from typing import List, Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ImageDownloader:
    """
    Enhanced image downloader with retry logic, timeout handling, and statistics
    """
    
    def __init__(self, 
                 max_retries: int = 3,
                 timeout: int = 30,
                 delay_between_retries: float = 1.0,
                 user_agent: str = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'):
        """
        Initialize downloader with configuration
        
        Args:
            max_retries: Maximum number of retry attempts
            timeout: Timeout in seconds for each download
            delay_between_retries: Delay between retries in seconds
            user_agent: User agent string for HTTP requests
        """
        self.max_retries = max_retries
        self.timeout = timeout
        self.delay_between_retries = delay_between_retries
        self.user_agent = user_agent
        
    def download_single_image(self, 
                             image_link: str, 
                             save_folder: str,
                             force_redownload: bool = False) -> Tuple[bool, Optional[str]]:
        """
        Download a single image with retry logic
        
        Args:
            image_link: URL of the image to download
            save_folder: Directory to save the image
            force_redownload: If True, redownload even if file exists
            
        Returns:
            Tuple of (success: bool, error_message: Optional[str])
        """
        if not isinstance(image_link, str) or not image_link.strip():
            return False, "Invalid image link"
        
        try:
            filename = Path(image_link).name
            if not filename:
                return False, "Could not extract filename from URL"
            
            image_save_path = os.path.join(save_folder, filename)
            
            # Skip if file already exists and we're not forcing redownload
            if os.path.exists(image_save_path) and not force_redownload:
                # Verify file is not empty
                if os.path.getsize(image_save_path) > 0:
                    return True, None
                else:
                    # File exists but is empty, remove it and redownload
                    os.remove(image_save_path)
            
            # Attempt download with retries
            for attempt in range(self.max_retries):
                try:
                    # Create request with custom headers
                    req = urllib.request.Request(
                        image_link,
                        headers={'User-Agent': self.user_agent}
                    )
                    
                    # Download with timeout
                    with urllib.request.urlopen(req, timeout=self.timeout) as response:
                        # Read image data
                        image_data = response.read()
                        
                        # Verify we got data
                        if len(image_data) == 0:
                            raise ValueError("Downloaded file is empty")
                        
                        # Write to file
                        with open(image_save_path, 'wb') as f:
                            f.write(image_data)
                    
                    # Verify file was written successfully
                    if os.path.exists(image_save_path) and os.path.getsize(image_save_path) > 0:
                        return True, None
                    else:
                        raise IOError("File not saved correctly")
                
                except (urllib.error.URLError, 
                       urllib.error.HTTPError, 
                       socket.timeout,
                       ConnectionError,
                       OSError,
                       ValueError) as ex:
                    
                    # On last attempt, return the error
                    if attempt == self.max_retries - 1:
                        error_msg = f"{type(ex).__name__}: {str(ex)}"
                        return False, error_msg
                    
                    # Wait before retrying (exponential backoff)
                    sleep(self.delay_between_retries * (attempt + 1))
            
            return False, "Max retries exceeded"
            
        except Exception as ex:
            return False, f"Unexpected error: {type(ex).__name__}: {str(ex)}"


def download_image_wrapper(args: Tuple) -> dict:
    """
    Wrapper function for multiprocessing
    
    Args:
        args: Tuple of (image_link, save_folder, downloader_config)
        
    Returns:
        Dict with download statistics
    """
    image_link, save_folder, config = args
    
    downloader = ImageDownloader(
        max_retries=config['max_retries'],
        timeout=config['timeout'],
        delay_between_retries=config['delay_between_retries'],
        user_agent=config['user_agent']
    )
    
    success, error = downloader.download_single_image(
        image_link, 
        save_folder,
        force_redownload=config['force_redownload']
    )
    
    return {
        'link': image_link,
        'success': success,
        'error': error,
        'filename': Path(image_link).name if isinstance(image_link, str) else None
    }


def download_images(image_links: List[str],
                   download_folder: str,
                   num_processes: int = 10,
                   max_retries: int = 3,
                   timeout: int = 30,
                   delay_between_retries: float = 1.0,
                   force_redownload: bool = False,
                   user_agent: str = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                   show_progress: bool = True,
                   log_errors: bool = True) -> dict:
    """
    Download multiple images in parallel with enhanced error handling
    
    Args:
        image_links: List of image URLs to download (can be list or pandas Series)
        download_folder: Directory to save images
        num_processes: Number of parallel download processes (default: 10)
        max_retries: Maximum retry attempts per image (default: 3)
        timeout: Timeout in seconds per download (default: 30)
        delay_between_retries: Delay between retries in seconds (default: 1.0)
        force_redownload: Redownload existing files (default: False)
        user_agent: User agent string for requests
        show_progress: Show progress bar (default: True)
        log_errors: Log error messages (default: True)
        
    Returns:
        Dictionary with download statistics
    """
    
    # Convert to list if pandas Series/DataFrame column
    if hasattr(image_links, 'tolist'):
        image_links = image_links.tolist()
    
    # Create download folder if it doesn't exist
    os.makedirs(download_folder, exist_ok=True)
    
    logger.info(f"Starting download of {len(image_links)} images to {download_folder}")
    logger.info(f"Configuration: processes={num_processes}, retries={max_retries}, timeout={timeout}s")
    
    # Pre-filter: Check which files already exist
    if not force_redownload:
        existing_files = set()
        links_to_download = []
        
        for link in image_links:
            if isinstance(link, str) and link.strip():
                filename = Path(link).name
                image_path = os.path.join(download_folder, filename)
                
                if os.path.exists(image_path) and os.path.getsize(image_path) > 0:
                    existing_files.add(link)
                else:
                    links_to_download.append(link)
            else:
                links_to_download.append(link)
        
        logger.info(f"Found {len(existing_files)} existing files, downloading {len(links_to_download)} new files")
        
        if len(links_to_download) == 0:
            logger.info("All files already exist. Download complete.")
            return {
                'total': len(image_links),
                'successful': len(existing_files),
                'failed': 0,
                'skipped': len(existing_files),
                'errors': []
            }
    else:
        links_to_download = image_links
        existing_files = set()
    
    # Prepare arguments for multiprocessing
    config = {
        'max_retries': max_retries,
        'timeout': timeout,
        'delay_between_retries': delay_between_retries,
        'force_redownload': force_redownload,
        'user_agent': user_agent
    }
    
    download_args = [(link, download_folder, config) for link in links_to_download]
    
    # Download images in parallel
    start_time = time()
    results = []
    
    with multiprocessing.Pool(processes=num_processes) as pool:
        if show_progress:
            iterator = tqdm(
                pool.imap(download_image_wrapper, download_args),
                total=len(links_to_download),
                desc="Downloading images",
                unit="img"
            )
        else:
            iterator = pool.imap(download_image_wrapper, download_args)
        
        for result in iterator:
            results.append(result)
        
        pool.close()
        pool.join()
    
    elapsed_time = time() - start_time
    
    # Compile statistics
    successful = len(existing_files) + sum(1 for r in results if r['success'])
    failed = sum(1 for r in results if not r['success'])
    errors = [{'link': r['link'], 'error': r['error']} for r in results if not r['success']]
    
    # Log results
    logger.info(f"\n{'='*80}")
    logger.info(f"Download Complete!")
    logger.info(f"{'='*80}")
    logger.info(f"Total images: {len(image_links)}")
    logger.info(f"Successfully downloaded: {successful - len(existing_files)}")
    logger.info(f"Already existed: {len(existing_files)}")
    logger.info(f"Failed: {failed}")
    logger.info(f"Success rate: {(successful/len(image_links)*100):.2f}%")
    logger.info(f"Time elapsed: {elapsed_time:.2f}s")
    logger.info(f"Speed: {len(links_to_download)/elapsed_time:.2f} images/sec")
    logger.info(f"{'='*80}\n")
    
    # Log errors if requested
    if log_errors and errors:
        logger.warning(f"\nFailed downloads ({len(errors)}):")
        for i, error_info in enumerate(errors[:10], 1):  # Show first 10 errors
            logger.warning(f"  {i}. {error_info['link'][:60]}... - {error_info['error']}")
        if len(errors) > 10:
            logger.warning(f"  ... and {len(errors) - 10} more errors")
    
    return {
        'total': len(image_links),
        'successful': successful,
        'failed': failed,
        'skipped': len(existing_files),
        'errors': errors,
        'elapsed_time': elapsed_time,
        'speed': len(links_to_download) / elapsed_time if elapsed_time > 0 else 0
    }


def verify_downloads(image_links: List[str], 
                    download_folder: str,
                    min_file_size: int = 100) -> dict:
    """
    Verify that downloaded images exist and are valid
    
    Args:
        image_links: List of image URLs that should be downloaded (can be list or pandas Series)
        download_folder: Directory where images were saved
        min_file_size: Minimum file size in bytes (default: 100)
        
    Returns:
        Dictionary with verification results
    """
    # Convert to list if pandas Series/DataFrame column
    if hasattr(image_links, 'tolist'):
        image_links = image_links.tolist()
    
    logger.info(f"Verifying {len(image_links)} images in {download_folder}...")
    
    valid = []
    missing = []
    corrupted = []
    
    for link in tqdm(image_links, desc="Verifying images", disable=not True):
        if not isinstance(link, str) or not link.strip():
            missing.append(link)
            continue
        
        filename = Path(link).name
        image_path = os.path.join(download_folder, filename)
        
        if not os.path.exists(image_path):
            missing.append(link)
        elif os.path.getsize(image_path) < min_file_size:
            corrupted.append(link)
        else:
            valid.append(link)
    
    logger.info(f"\nVerification Results:")
    logger.info(f"  Valid: {len(valid)}")
    logger.info(f"  Missing: {len(missing)}")
    logger.info(f"  Corrupted: {len(corrupted)}")
    
    return {
        'valid': valid,
        'missing': missing,
        'corrupted': corrupted,
        'validity_rate': len(valid) / len(image_links) * 100 if len(image_links) > 0 else 0
    }


# Example usage and testing
if __name__ == "__main__":
    # Test with sample URLs
    test_links = [
        "https://example.com/image1.jpg",
        "https://example.com/image2.jpg",
    ]
    
    results = download_images(
        test_links,
        "./test_images",
        num_processes=2,
        max_retries=2,
        timeout=10
    )
    
    print(f"\nDownload results: {results}")

# qsub -I -q standard -P col8385.course -l select=1:ncpus=20:ngpus=1:centos=skylake -l walltime=24:00:00