import asyncio
from datetime import timezone
import random
import time
import re
import discord
import requests
import feedparser

from ..data import DISCORD_USERNAME_TO_TRAINING_ALIAS, TRAINING_ALIAS_TO_DISCORD_USERNAME
from ..util.reddit_types import RedditEntry, RedditFeed
from ..tools.view_lancedb import MyDBConn, get_last_reddit_fetch_timestamp, get_last_sent_timestamp, reset_subreddit_rows, set_last_reddit_fetch_timestamp
from ..util.utils import standard_now
from .prompting import contextualize_prompt_for_convo, get_content_with_embeds

def process_original_content_mentions(message: discord.Message, bot_user_id: int | None = None) -> str | None:
    """
    Replaces special <@123> syntax with @name, where @name prefers the training data version. 
    If no training data version, it's the normal @display-name expected in Discord UI.
    Removes the mention of the bot itself, no benefit to the LLM response.
    """
    return process_original_content_mentions2(message.content, set(message.mentions), bot_user_id)

def process_original_content_mentions2(
    content: str,
    mentions: set[discord.User | discord.Member],
    bot_user_id: int | None = None) -> str | None:

    if bot_user_id is not None:
        content = content.replace(f'<@{str(bot_user_id)}>', '').strip()
        if len(content) <= 0:
            return None

    for m in mentions:
        content_substr = f'<@{m.id}>'
        training_alias = DISCORD_USERNAME_TO_TRAINING_ALIAS.get(m.name)
        if training_alias is None:
            content = content.replace(content_substr, f'@{m.display_name}')
        else:
            content = content.replace(content_substr, training_alias)
    return content

def get_response_reverse_mention_map(
    mentionable: set[discord.User | discord.Member], bot_user_name: str) -> list[tuple[str, str]]:

    """
    If LLM randomly decides to generate a display name in `mentionable`, then it should end up tagging them.

    In addition, if a common LLM training data alias is outputted, 
    then it will try to tag that person, otherwise a random person in `mentionable` to at least tag someone. 

    Both above can be true, meaning a training data person is tagged by both its training data name and current display name.

    Bot will never be tagged.

    Args:
        mentionable: Not the same as "mentions" when reading from Discord.
            This can be literally anybody mentionable by the bot,
            but usually we don't have access to their ID if they weren't included in the original message.
    """

    reverse_map = []
    mentionable_people = [m for m in mentionable if m.name != bot_user_name]
    mentionable_name_to_id = dict([(m.name, m.id) for m in mentionable_people])
    if len(mentionable_name_to_id) >= 1:
        mentionable_ids = [x[1] for x in mentionable_name_to_id.items()]
        for alias, name in TRAINING_ALIAS_TO_DISCORD_USERNAME.items():
            id_if_mentioned = mentionable_name_to_id.get(name)
            if id_if_mentioned is None:
                reverse_map.append((alias, f'<@{random.choice(mentionable_ids)}>'))
            else:
                reverse_map.append((alias, f'<@{id_if_mentioned}>'))
        for mp in mentionable_people:
            reverse_map.append((f'@{mp.display_name}', f'<@{mp.id}>'))

    print('[Reverse Mention Map]', reverse_map)
    return reverse_map

def process_response_content_mentions(mentionable: set[discord.User | discord.Member], bot_response: str, bot_user_name: str) -> str:
    reverse_map = get_response_reverse_mention_map(mentionable, bot_user_name)
    for alias, discord_mention_format in reverse_map:
        bot_response = bot_response.replace(alias, discord_mention_format)
    return bot_response

async def get_replied_to_msg(msg: discord.Message, channel: discord.TextChannel) -> discord.Message | None:
    if msg.reference is None:
        return None

    if msg.reference.resolved is not None: # Look up reply already there
        if isinstance(msg.reference.resolved, discord.Message): # Google: `resolved` = Included alongside the message 
            print('DEBUG Found replied-to via resolved')
            return msg.reference.resolved
        else:
            return None # Ref is deleted, no result
    elif msg.reference.message_id is not None: # Look up method #2
        try:
            print('SLOW get_replied_to_msg', msg.author.name, msg.content)
            return await channel.fetch_message(msg.reference.message_id)
        except Exception as e:
            print(f'Unexpected: Error {e} while fetching message reference, message = {msg.content}, author = {msg.author.name}. Treating as having no reference.')
            return None
    print('Unexpected msg.reference is defined but cannot resolve a message', msg.reference)
    return None

def mentions_bot(bot_user_name: str, mentions: set[discord.User | discord.Member]) -> bool:
    for m in mentions:
        if m.name == bot_user_name:
            return True
    return False

def should_write_directly(
    channel_being_read: discord.TextChannel,
    guild_being_read: discord.Guild,
    write_channel_names: set[str]) -> bool:

    return channel_being_read.name in write_channel_names and \
            channel_being_read.permissions_for(guild_being_read.me).send_messages

async def gradually_type(channel: discord.TextChannel, response: str):
    # Probably do not need to care if line is too long for Discord, due to nature of messages
    lines = re.split(r'\n', response)
    for _l in lines:
        l = _l.strip()
        if l: 
            async with channel.typing():
                word_count = len(re.findall(r'[\n\s]+', l)) + 1
                #print('DEBUG WC', word_count)
                await asyncio.sleep(max(1, word_count // 3))
                await channel.send(l)
            await asyncio.sleep(1)

async def msg_to_str(m: discord.Message, contextualize: bool, channel: discord.TextChannel) -> str:
    """
    Converts a Discord message to 1 line in the input to the LLM. 
    Takes into account display name, embeds and quoting/replying to someone else.
    The quoting doesn't recurse and for the purpose of LLM, will look like the replied-to message was simply typed right above the response.
    Also not bothering to handle mentions in the message being replied to, instead delete the mentions.
    Avoid newlines when separating embeds, this looks pretty confusing since newline is the natural separator between users in training data.
    If user types newlines themselves, it is ambiguous whether this is okay at the moment... but not too frequent.
    """

    main_str = get_content_with_embeds(m)
    if contextualize:
        # e.g. mainDisplayName> [Title / Desc] [Title2 / Desc2] This is a message.
        main_str = contextualize_prompt_for_convo(m.author.display_name, main_str)

    replied_to_str: str | None = None
    replied_to: discord.Message | None = await get_replied_to_msg(m, channel)
    if replied_to is not None:
        replied_to_content = get_content_with_embeds(replied_to)
        replied_to_content = re.sub(r'<@\d+>', '', replied_to_content)
        if contextualize:
            # e.g. repliedToDisplayName> Original message but not recursing, but has embeds
            replied_to_str = contextualize_prompt_for_convo(replied_to.author.display_name, replied_to_content)
        else:
            replied_to_str = replied_to_content

    # e.g. repliedTo> [Embed] Original\nresponder> [Embed] Response
    # e.g. [Embed] Original\n[Embed] Response
    return main_str if replied_to_str is None else replied_to_str + '\n' + main_str

def chunk_whole_users(msgs: list[discord.Message], chunk_char_len: int = 300) -> list[list[discord.Message]]:
    """
    Groups messages into chunks/conversations but starts a new chunk at author transitions
    and when current chunk/conversation is too big.
    """
    if len(msgs) <= 0 or chunk_char_len <= 0: 
        return []

    result: list[list[discord.Message]] = []

    curr_chunk: list[discord.Message] = []
    curr_chunk_char_len = 0
    last_author = ''
    for m in msgs:
        if m.author.name != last_author and curr_chunk_char_len >= chunk_char_len:
            result.append(curr_chunk)
            curr_chunk = []
            curr_chunk_char_len = 0

        curr_chunk.append(m)
        curr_chunk_char_len += len(m.content) 
        last_author = m.author.name

    if len(curr_chunk) >= 1:
        result.append(curr_chunk)

    return result

def fetch_reddit_rss(subreddit: str) -> RedditFeed:
    rss_url = f'https://www.reddit.com/r/{subreddit}/.rss'
    headers = {'User-Agent': 'Mozilla/5.0 (compatible; MyRSSReader/1.0)'}
    feed = feedparser.parse(rss_url, request_headers=headers)
    entries = []
    if len(feed.entries) <= 0:
        raise Exception('Empty RSS entries, probably blocked')
    for entry in feed.entries:
        if not entry.links:
            raise Exception('Missing links in RSS output')
        title = str(entry.title) # All missing lookups should throw
        href = str(entry.links[0]['href'])
        entries.append(RedditEntry(title=title, url=href, response=None))
    return RedditFeed(entries=entries)

def fetch_reddit_json(subreddit: str) -> RedditFeed:
    url = f'https://www.reddit.com/r/{subreddit}/.json'
    headers = {'User-Agent': 'Mozilla/5.0 (compatible; MyRSSReader/1.0)'}
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    data = response.json()

    entries = []
    for child in data['data']['children']:
        post = child['data']
        title = post['title']
        url = post['url']
        entries.append(RedditEntry(title=title, url=url, response=None))
    if len(entries) <= 0:
        raise Exception('Empty JSON entries')

    return RedditFeed(entries=entries)

def try_prefetch_all_subreddits(db: MyDBConn, subreddits: list[str], every_x_hours: int = 12):
    SECONDS_IN_HOURS = 3600
    every_x_hours_seconds = every_x_hours * SECONDS_IN_HOURS
    d = get_last_reddit_fetch_timestamp(db)
    now = standard_now()
    if d is None or (standard_now() - d).total_seconds() >= every_x_hours_seconds:
        print(f'Prefetching subreddits {subreddits}, now = {now}, last fetch = {d}')
        for sr in subreddits:
            _prefetch_one_subreddit(db, sr)
        set_last_reddit_fetch_timestamp(db, now)
    else:
        print(f'Minutes till next subreddit prefetch: {(every_x_hours_seconds - (standard_now() - d).total_seconds()) / 60:.2f}')

def _prefetch_one_subreddit(db: MyDBConn, subreddit: str):
    try:
        feed = fetch_reddit_rss(subreddit)
    except Exception:
        try:
            feed = fetch_reddit_json(subreddit)
        except Exception:
            print(f'Both RSS and JSON FAILED for subreddit {subreddit}, removing subreddit')
            reset_subreddit_rows(db, subreddit, None)
            return

    reset_subreddit_rows(db, subreddit, feed)
    print(f'Stored {len(feed.entries)} rows for subreddit {subreddit}')

def get_channel_key(guild: discord.Guild, channel: discord.TextChannel) -> str:
    return f'{guild.name}.{channel.name}'

def is_channel_rate_limited(db: MyDBConn, channel_key: str, interval_seconds: float) -> tuple[bool, float]:
    now = time.time()
    last_time_dt = get_last_sent_timestamp(db, channel_key)
    last_time: float = last_time_dt.replace(tzinfo=timezone.utc).timestamp() if last_time_dt else 0
    secs_passed = now - last_time
    remaining = interval_seconds - secs_passed
    return (remaining >= 1, remaining)
