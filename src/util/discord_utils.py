import asyncio
from collections.abc import Awaitable
from datetime import datetime, timezone
import random
import time
import re
from typing import Callable
import discord
from discord.ext import commands
import requests
import feedparser

from ..data import DISCORD_USERNAME_TO_TRAINING_ALIAS, TRAINING_ALIAS_TO_DISCORD_USERNAME
from ..util.reddit_types import RedditEntry, RedditFeed
from ..tools.view_lancedb import MyDBConn, get_last_reddit_fetch_timestamp, get_last_sent_timestamp, reset_subreddit_rows, set_last_reddit_fetch_timestamp
from ..util.utils import fatal, standard_now
from .prompting import contextualize_prompt_for_convo

def process_original_content_mentions(message: discord.Message, bot_user_id: int | None = None) -> str | None:
    """
    e.g. Hello <@123> and <@456> -> Hello @BurntDevil and @newguy, where @BurntDevil is actually @burnt on Discord (known person),
    but @newguy is @newguy on Discord (unknown person). Now more LLM-readable.
    Note tagging the bot is same as @newguy.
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
            content = content.replace(content_substr, f'@{m.name}')
        else:
            content = content.replace(content_substr, training_alias)
    return content

def get_training_alias_to_real_mention(mentions: set[discord.User | discord.Member], bot_user_name: str) -> list[tuple[str, str]]:
    """
    Maps training aliases to real Discord mention strings based on who was mentioned in the message.
    """
    training_alias_to_real_mention = []
    mentioned_username_to_id = dict([(m.name, m.id) for m in mentions if m.name != bot_user_name])
    if len(mentioned_username_to_id) >= 1:
        mentioned_ids = [x[1] for x in mentioned_username_to_id.items()]
        for alias, username in TRAINING_ALIAS_TO_DISCORD_USERNAME.items():
            id_if_mentioned = mentioned_username_to_id.get(username)
            if id_if_mentioned is None:
                training_alias_to_real_mention.append((alias, f'<@{random.choice(mentioned_ids)}>'))
            else:
                training_alias_to_real_mention.append((alias, f'<@{id_if_mentioned}>'))
    print('[Mention Map]', training_alias_to_real_mention)
    return training_alias_to_real_mention

def process_response_content_mentions(mentions: set[discord.User | discord.Member], bot_response: str, bot_user_name: str) -> str:
    """
    e.g. Original mentions = mbx, ayb.
    Then LLM output: Hello @Moglai Bap, @starqi, @wtfisthis -> Hello <@123>, <@456>, <@456>, 
    where 456 is actually @ayb, 123 is mbx, because mbx mapped to the real person, then starqi, wtfisthis 
    map to nobody, so it randomizes to ayb by chance.
    """
    training_alias_to_real_mention = get_training_alias_to_real_mention(mentions, bot_user_name)
    for alias, discord_mention_format in training_alias_to_real_mention:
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

async def get_contextualized_username(msg: discord.Message, guild: discord.Guild) -> str:
    member: discord.Member
    if isinstance(msg.author, discord.Member): # Member: the more narrow proper type for a person in a guild
        member = msg.author
    else:
        _member = guild.get_member(msg.author.id) # From cache
        if _member: 
            member = _member
        else:
            try:
                print('SLOW fetch_member', msg.author.name)
                member = await guild.fetch_member(msg.author.id)
                print('DEBUG cache test', guild.get_member(msg.author.id))
            except discord.NotFound:
                print(f'DEBUG Unexpected member ID not found, using Discord name {msg.author.name}')
                return msg.author.name

    #print('DEBUG nick vs name vs global vs display', member.nick, member.name, member.global_name, member.display_name)
    return member.display_name # This is the one to use, matching real visuals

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

async def msg_to_str(m: discord.Message, contextualize: bool, channel: discord.TextChannel, guild: discord.Guild) -> str:
    """
    Converts a Discord message to 1 line in the input to the LLM. 
    Takes into account display name, embeds and quoting/replying to someone else.
    The quoting is only 1 level deep and for the purpose of LLM, will look like the replied-to message was simply typed right above the response.
    Avoid newlines when separating embeds, this looks pretty confusing since newline is the natural separator between users in training data.
    If user types newlines themselves, it is ambiguous whether this is okay at the moment... but not too frequent.
    """

    # e.g. [Title / Desc] [Title2 / Desc2] This is a message.
    main_str = m.content if len(m.embeds) <= 0 \
            else ' '.join(['[' + (e.title or '') + ' / ' + (e.description or '') + ']' 
                            for e in m.embeds if e.title or e.description]) + ' ' + m.content
    # e.g. mainDisplayName> [Title / Desc] [Title2 / Desc2] This is a message.
    if contextualize:
        main_username = await get_contextualized_username(m, guild)
        main_str = contextualize_prompt_for_convo(main_username, main_str)

    replied_to_str: str | None = None
    replied_to: discord.Message | None = await get_replied_to_msg(m, channel)
    if replied_to is not None:
        if contextualize:
            replied_to_username = await get_contextualized_username(replied_to, guild)
            # e.g. repliedToDisplayName> Original message WITHOUT bothering to recursively expand embeds and more replies
            replied_to_str = contextualize_prompt_for_convo(replied_to_username, replied_to.content)
        else:
            replied_to_str = replied_to.content

    # e.g. repliedTo> [Embed] Original\nresponder> [Embed] Response
    # e.g. [Embed] Original\n[Embed] Response
    return main_str if replied_to_str is None else replied_to_str + '\n' + main_str

def chunk_whole_users(msgs: list[discord.Message], chunk_char_len: int = 600) -> list[list[discord.Message]]:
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
