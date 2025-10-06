"""
Script to download a file from Google Drive using PyDrive2.

Setup Google side: https://developers.google.com/drive/api/v3/quickstart/python

Instructions:
0. gpg -d ../../credentials/client_secrets.json.gpg > client_secrets.json
1. Install dependencies: pip install pydrive2
2. Run the script: python download_from_gdrive.py <file_id> <local_save_path>
"""

import sys
import os
from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive

def download_from_drive(file_id: str, local_save_path: str):
    # Authenticate and create the PyDrive client
    gauth = GoogleAuth()
    gauth.CommandLineAuth()  # Use this for remote/headless VMs
    drive = GoogleDrive(gauth)

    try:
        # Get the file by ID
        file = drive.CreateFile({'id': file_id})
        
        # Get file info first
        file.FetchMetadata()
        file_title = file['title']
        
        # If local_save_path is a directory, use the original filename
        if os.path.isdir(local_save_path):
            local_save_path = os.path.join(local_save_path, file_title)
            
        # Download the file content
        file.GetContentFile(local_save_path)
        print(f"Successfully downloaded '{file_title}' (ID: {file_id})")
        print(f'Saved to: {local_save_path}')
        
    except Exception as e:
        print(f'Error downloading file: {e}')
        sys.exit(1)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python download_from_gdrive.py <file_id> <local_save_path>')
        print('Note: local_save_path can be either a file path or a directory')
        sys.exit(1)
    file_id = sys.argv[1]
    local_path = sys.argv[2]
    download_from_drive(file_id, local_path) 
