"""
Script to upload a file to Google Drive using PyDrive2.

Setup Google side: https://developers.google.com/drive/api/v3/quickstart/python

Instructions:
0. gpg -d ../../credentials/client_secrets.json.gpg > client_secrets.json
1. Install dependencies: pip install pydrive2
2. Run the script: python upload_to_gdrive.py <local_file_path> [<drive_folder_id>]
"""

import sys
from typing import Any
from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive

def upload_to_drive(local_file_path: str, drive_folder_id: str | None = None):
    gauth = GoogleAuth()
    gauth.CommandLineAuth()
    drive = GoogleDrive(gauth)

    file_metadata: Any = {'title': local_file_path.split('/')[-1]}
    if drive_folder_id:
        file_metadata['parents'] = [{'id': drive_folder_id}]
    file = drive.CreateFile(file_metadata)
    file.SetContentFile(local_file_path)
    file.Upload()
    print(f"Uploaded '{local_file_path}' to Google Drive with file ID: {file['id']}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python upload_to_gdrive.py <local_file_path> [<drive_folder_id>]')
        sys.exit(1)
    local_file = sys.argv[1]
    folder_id = sys.argv[2] if len(sys.argv) > 2 else None
    upload_to_drive(local_file, folder_id) 
