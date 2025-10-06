import argparse
import json
import re
import io

# Visually determine what is too long to be context 
# Then can generate smaller or larger varieties, where smaller is like a quick response, whereas big = thinking more
# Note BIG RAPS take too much space 'smokin hot dogs'
WORDS_PER_SAMPLE = 250
ME_TOKEN = '<|me|>'
OTHER_TOKEN = '<|other|>'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('json_file', type=str)
    parser.add_argument('output_file', type=str)
    parser.add_argument('user', type=str, help='Username to extract content for')
    parser.add_argument('--append', action='store_true')
    ##################################################
    # Format:
    # Sample delimiter is either \n (old) or \n\n (new)
    # \n\n handling is a bit ridiculous to not get too many \n, programming exercise!
    # \n\n goal: preserve natural Discord look and natural newlines per message
    ##################################################
    parser.add_argument('--old_format', action='store_true', help='Use old format where everything was on 1 long line')
    parser.add_argument('--new_monologue', action='store_true', help='When using new format, discard other users messages and don\'t use any special tokens')
    args = parser.parse_args()

    with open(args.json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    with open(args.output_file, 'a' if args.append else 'w', encoding='utf-8') as f_out:

        ##################################################
        # Loop state
        # Bugs -> remember to track ALL vars

        current_sample_words = 0

        # New format only
        # Each time we want to write \n, merge it with the previous \n if any
        # Always refresh wrote_newline after every write
        # Double check by searching for \n\n\n in output
        # Double check by searching for said:.*\n\n (if double \n, then speaker cannot be other)
        wrote_newline = False

        # New format only
        last_msg_was_other = False

        buffer = io.StringIO() # nonlocal can change this var like a C pointer

        ##################################################

        def end_sample():
            nonlocal wrote_newline
            nonlocal buffer
            nonlocal current_sample_words

            if wrote_newline:
                buffer.write('\n')
            else:
                buffer.write('\n\n')
            wrote_newline = True
            current_sample_words = 0
            f_out.write(buffer.getvalue())
            buffer = io.StringIO()

        def end_sample_keep_user_last():
            if args.new_monologue:
                end_sample()
                return

            nonlocal wrote_newline
            nonlocal buffer
            nonlocal current_sample_words

            output_value = buffer.getvalue()
            last_me_token = output_value.rfind(ME_TOKEN)
            last_other_token = output_value.rfind(OTHER_TOKEN)

            simple_double_n = False
            if last_me_token <= -1:
                simple_double_n = False # User is not the last one talking
            elif last_other_token <= -1:
                simple_double_n = True # Only user is talking
            else: # \n\n if user is last one talking
                simple_double_n = last_me_token > last_other_token

            if simple_double_n:
                end_sample()
            else:
                if last_me_token >= 0:
                    other_start = output_value.find(OTHER_TOKEN, last_me_token)
                    if other_start <= -1:
                        raise Exception('Unexpected state: ' + output_value[last_me_token:])
                    else:
                        prefix = output_value[:other_start]
                        if len(prefix) <= 0:
                            raise Exception('Unexpected empty message when getting \'prefix\': ' + output_value)
                        f_out.write(prefix)
                        if prefix[-1] == '\n':
                            f_out.write('\n')
                        else:
                            f_out.write('\n\n')
                        wrote_newline = True

                        trail = output_value[other_start:]
                        print('Keeping non-user trail for next sample:', trail.replace('\n', '\\n'))
                        buffer = io.StringIO()
                        buffer.write(trail)
                        current_sample_words = len(re.split('\\ +', trail))
                        wrote_newline = trail[-1] == '\n'
                else:
                    print('Discarding whole sample, user is never speaking:', output_value.replace('\n', '\\n'))
                    wrote_newline = True # This one is confusing, but we pretend like we just outputted \n\n, or very start of output
                    current_sample_words = 0
                    buffer = io.StringIO()

        for message in data:
            content = message.get('content', '').strip()
            author = message.get('author')
            is_user = author == args.user

            # Skip system messages and empty content
            if content in ['Joined the server.', 'Pinned a message.'] or not content:
                continue

            if args.old_format:
                # Only process messages from the specified user
                if not is_user:
                    continue
                # No inter-line breaks since one line
                content = content.replace('\n', ' ').replace('\r', '') # Pretend \r does not exist
            else:
                content = content.replace('\r', '') # Make \r not exist
                if is_user:
                    content = re.sub('\n\n+', '\n', content) # Maximum 1 consecutive \n
                    content = content.replace('\n', ' \n ') # Make \n its own word, not a\nb, or \nb
                    if last_msg_was_other: # Others -> user
                        if not args.new_monologue:
                            content = f'{ME_TOKEN}I replied: ' + content
                    # Else: user -> user
                    last_msg_was_other = False
                else:
                    if args.new_monologue:
                        continue

                    p = f'{OTHER_TOKEN}{author} said: '
                    content = content.replace('\n', f'\n{p}') # Make others' messages have a prefix per line, even for internal \n
                    last_msg_was_other = True
                    content = p + content

            # For old format, these are just words all separated by spaces
            # For new format, must avoid split by newlines here to preserve newlines as WORDS THEMSELVES,
            # preserving message structure
            words = re.split('\\ +', content)
            
            if args.old_format:
                if current_sample_words > 0 and current_sample_words + len(words) > WORDS_PER_SAMPLE:
                    f_out.write('\n')
                    current_sample_words = 0
                for word in words:
                    if current_sample_words >= WORDS_PER_SAMPLE:
                        print('WARNING: Very long message', content)
                        f_out.write('\n')
                        current_sample_words = 0
                    f_out.write(word)
                    f_out.write(' ')
                    current_sample_words += 1
            else:
                if current_sample_words > 0 and current_sample_words + len(words) > WORDS_PER_SAMPLE:
                    end_sample_keep_user_last()

                for i, word in enumerate(words):
                    if current_sample_words >= WORDS_PER_SAMPLE:
                        end_sample_keep_user_last()

                    new_line_word = word == '\n'
                    if not new_line_word or not wrote_newline:
                        buffer.write(word)
                        wrote_newline = new_line_word

                    if not wrote_newline and i < len(words) - 1:
                        buffer.write(' ')
                    current_sample_words += 1

                if not wrote_newline:
                    buffer.write('\n')
                    wrote_newline = True

        if not args.old_format:
            end_sample_keep_user_last()

if __name__ == '__main__':
    main() 
