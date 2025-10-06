import argparse
import json

##################################################
# DEPRECATED

parser = argparse.ArgumentParser()
parser.add_argument('json_file', type=str)
parser.add_argument('output_file', type=str)
parser.add_argument('--append', action='store_true')
args = parser.parse_args()

#HOURS_BETWEEN_CONVOS = 2
WORDS_PER_LINE = 1000

with open(args.json_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

with open(args.output_file, 'a' if args.append else 'w', encoding='utf-8') as f_out:

    #last_date = None
    last_author = None
    i = 0

    # Collect author tokens
    author_to_token = {}
    for message in data:
        author = message.get('author')
        if author:
            author_to_token[author] = f'<|{author}|>'

    # Author will change between messages, no repeat authors
    messages2 = []
    for message in data:
        content = message.get('content').strip()
        if 'Joined the server.' == content or \
           'Pinned a message.' == content:
            print('Skipping system message', content, i)
            continue
        if content == '':
            print('Skipping empty message', i)
            continue
        content = content.replace('\n', ' ').replace('\r', ' ')

        author = message.get('author')
        # Date no longer used, but keeping it for now
        date = message.get('timestamp') 
        if not date or not author: 
            print('Missing date or author, skipping', message, i)
            continue
        author_token = author_to_token.get(author)
        if not author_token:
            raise ValueError(f'Unexpected author token not found for author: {author}')

        if messages2 and messages2[-1][0] == author_token:
            messages2[-1] = (author_token, messages2[-1][1] + ' ' + content)
        else:
            messages2.append((author_token, content))

    # Output messages, try to put all on 1 line across all authors, until we hit WORDS_PER_LINE,
    # also prefer to not split one person's message across lines.
    # So that each line/sequence contains a filled up training sequence, filled with a conversation, but
    # avoid splitting a person's message across lines unless absolutely necessary.
    c = 0
    for author_token, content in messages2:

        # Intentionally crash if bad format
        #try:
        #    date = datetime.strptime(date, '%Y-%m-%dT%H:%M:%S.%f%z')
        #except ValueError as e:
        #    try:
        #        date = datetime.strptime(date, '%Y-%m-%dT%H:%M:%S%z')
        #    except ValueError as e:
        #        print(f'Error parsing date: {date} - {e}')
        #        raise e

        #write_end_of_text = False
        #if last_date and date - last_date > timedelta(hours=HOURS_BETWEEN_CONVOS):
        #    print(f'Skipping long gap between messages: {last_date} and {date}, {i}')
        #    write_end_of_text = True
        #new_str = '<|endoftext|>\n' if write_end_of_text else ''
        #append = author == last_author and not write_end_of_text
        #if append:
        #    new_str += f'. {content}'
        #else:
        #    new_str += f' {author_token} {content}'

        words = content.split(' ')
        if i >= 1:
            f_out.write('<|endoftext|>')
            if len(words) + c > WORDS_PER_LINE:
                f_out.write('\n')
                c = 0

        f_out.write(author_token)
        for w in words:
            if c >= WORDS_PER_LINE:
                f_out.write('\n')
                c = 0
            f_out.write(w)
            f_out.write(' ')
            c += 1

        #last_date = date
        last_author = author
        i += 1
