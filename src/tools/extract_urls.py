import re
import sys
from pathlib import Path

from ..util.utils import SOME_URL_REGEX

def extract_urls(text: str) -> list[str]:
    urls = re.findall(SOME_URL_REGEX, text, re.IGNORECASE)
    # Remove trailing punctuation that might not be part of URL, e.g. www.com., or www.com,
    cleaned_urls: list[str] = []
    for url in urls:
        url = re.sub(r'[.,;:!?)\]}]+$', '', url)
        cleaned_urls.append(url)
    return cleaned_urls

def main():
    if len(sys.argv) != 2:
        print('Usage: python extract_urls.py <input_file>')
        sys.exit(1)
    
    input_file = Path(sys.argv[1])
    if not input_file.exists():
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception as e:
        print(f'Error reading file: {e}', file=sys.stderr)
        sys.exit(1)
    
    urls = extract_urls(text)
    unique_urls = sorted(set(urls))
    for url in unique_urls:
        print(url)

if __name__ == '__main__':
    main()
