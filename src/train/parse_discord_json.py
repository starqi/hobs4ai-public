
# Converts ridiculously large output from Discord extractor to data we need

import json
import sys

def main():
    if (len(sys.argv) < 2):
        print('Usage: python parse_discord_json.py <json_file>')
        sys.exit(1)

    with open(sys.argv[1], 'r', encoding='utf-8') as f:
        data = json.load(f)

    items = []
    for message in data.get('messages', []):
        content = message.get('content', '')
        timestamp = message.get('timestamp', '')
        author = message.get('author', {}).get('name', '')
        items.append((content, author, timestamp))

    output = []
    for content, author, timestamp in items:
        output.append({'content': content, 'author': author, 'timestamp': timestamp})
    print(json.dumps(output))

if __name__ == '__main__':
    main()
