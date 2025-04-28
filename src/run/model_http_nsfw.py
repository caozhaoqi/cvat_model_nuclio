# -*- coding: utf-8 -*-
"""
Time:     2025/4/28 11:42
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     model_http_nsfw.py
date:     2025/4/28.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import requests
import base64
import json
import argparse
import os
import sys
import time

def classify_video(nuclio_url: str, video_path: str, timeout: int = 300):
    """
    Calls the Nuclio NSFW detection API for a given video file.

    Args:
        nuclio_url: The full URL of the Nuclio function endpoint.
        video_path: The path to the local video file.
        timeout: Request timeout in seconds.

    Returns:
        A dictionary containing the classification result from the API,
        or None if an error occurred.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'", file=sys.stderr)
        return None

    print(f"Processing video: {video_path}")

    try:
        # 1. Read video file and encode to base64
        print("Reading and encoding video file...")
        with open(video_path, "rb") as f:
            video_bytes = f.read()
            video_b64 = base64.b64encode(video_bytes).decode('utf-8')
        print(f"Video size: {len(video_bytes) / (1024*1024):.2f} MB, Base64 length: {len(video_b64)}")

        # 2. Prepare JSON payload (Python dictionary)
        payload = {
            "video_base64": video_b64
        }
        # Headers: Content-Type will be set automatically by requests when using json=,
        # but setting it explicitly doesn't hurt.
        headers = {
            "Content-Type": "application/json",
            # Add any other required headers like API keys if you configured them
            # "X-Api-Key": "YOUR_API_KEY"
        }

        # 3. Send POST request - Using the json= parameter is CORRECT
        print(f"Sending request to {nuclio_url} (Timeout: {timeout}s)...")
        start_time = time.time()
        response = requests.post(nuclio_url,
                                 headers=headers,  # headers is technically optional here
                                 json=payload,     # Correctly serializes dict to JSON
                                 timeout=timeout)
        end_time = time.time()
        print(f"Request completed in {end_time - start_time:.2f} seconds.")

        # 4. Process response
        print(f"Response Status Code: {response.status_code}")
        if response.status_code == 200:
            try:
                result = response.json()
                return result
            except json.JSONDecodeError:
                print("Error: Failed to decode JSON response from API.", file=sys.stderr)
                print(f"Raw response text: {response.text[:500]}...", file=sys.stderr) # Print partial response
                return None
        else:
            print(f"Error: API request failed.", file=sys.stderr)
            print(f"Response text: {response.text}", file=sys.stderr)
            return None

    except requests.exceptions.Timeout:
        print(f"Error: Request timed out after {timeout} seconds.", file=sys.stderr)
        return None
    except requests.exceptions.RequestException as e:
        print(f"Error: An error occurred during the request: {e}", file=sys.stderr)
        return None
    except FileNotFoundError: # Should be caught earlier, but for safety
        print(f"Error: Video file disappeared before processing: '{video_path}'", file=sys.stderr)
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)
        return None

if __name__ == "__main__":
    # --- Using hardcoded values for testing ---
    # parser = argparse.ArgumentParser(description="Call Nuclio NSFW video detection API.")
    # parser.add_argument("--url", required=True, help="Full URL of the Nuclio function endpoint.")
    # parser.add_argument("--video_path", required=True, help="Path to the local video file.")
    # parser.add_argument("--timeout", type=int, default=300, help="Request timeout in seconds (default: 300).")
    #
    # args = parser.parse_args()
    # url = args.url
    # video_path = args.video_path
    # timeout_seconds = args.timeout
    # --- End argparse section ---

    # Hardcoded values for direct execution
    url = "http://192.168.10.158:32804" # Replace with your actual Nuclio function URL if different
    video_path = '/Users/zg/Downloads/标注/2_annotated.mp4' # Replace with your actual video path
    timeout_seconds = 300 # Adjust timeout if needed

    classification_result = classify_video(url, video_path, timeout_seconds)

    if classification_result:
        print("\n--- Classification Result ---")
        # Pretty print the JSON result
        print(json.dumps(classification_result, indent=2))

        # You can also access specific fields directly:
        is_nsfw = classification_result.get('is_nsfw', 'N/A')
        score = classification_result.get('max_nsfw_score', 'N/A')
        print("\nSummary:")
        print(f"  Is NSFW: {is_nsfw}")
        print(f"  Max NSFW Score: {score}")
    else:
        print("\nVideo classification failed.")
        sys.exit(1) # Exit with error code if failed