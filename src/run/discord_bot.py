from datetime import timezone
import random
import time
import asyncio
from typing import cast
import discord
from discord.ext import commands, tasks
import argparse
import json

from ..util.similarity import get_simple_word_percentage_of_response_in_input
from ..util.utils import standard_now, swallow_exceptions
from ..util.prompting import contextualize_news
from ..tools.view_lancedb import connect, get_last_ran_timestamp, get_subreddit_rows, mark_url_with_response, set_last_ran_timestamp, set_last_sent_timestamp, get_sent_channels, add_sent_channel
from ..util.discord_utils import chunk_whole_users, get_channel_key, gradually_type, is_channel_rate_limited, mentions_bot, msg_to_str, process_original_content_mentions2, process_response_content_mentions, should_write_directly, try_prefetch_all_subreddits
from ..util.generation import TextGenerator

# [Last sent timestamp logic]
# The only purpose of last sent timestamp is news/cluster avoiding spamming a channel. 
# When reading user messages from channel A but writing to channel B,
# write channel B needs to have its last sent timestamp updated, NOT the read channel. 
# There is no point updating the read channel last sent timestamp because bot doesn't write to it. 
# e.g. Multiple read channels -> all write to the same channel with no throttle for user messages,
# but require complete silence for 5 minutes in order for a news item to appear.

NEWS_PROBABILITY_OTHERWISE_CLUSTER = 0.65
EARLY_TERM_SIMILARITY_THRESHOLD = 0.25
NEWS_INTEREST_THRESHOLD = 0.1
NATURAL_RESPONSE_INTEREST_THRESHOLD = 0.07
NATURAL_RESPONSE_ELABORATION_THRESHOLD1 = 0.15
CLUSTER_SENTENCE_COUNT = 5
LAST_NATURAL_MSGS_TO_PULL = 50
# Not bothering to configure because if you want human like response patterns, turn off the whole bot for an hour to "come back" later, 
# but while it's here, it's a few minutes between monologues
MONOLOGUE_INTERVAL_SECONDS = 300
NEWS_ATTEMPTS = 3
SUBREDDITS = ['worldnews', 'AskReddit'] # Titles need to be readable as normal English
    
# Currently unused but useful
IRRELEVANT_REACTIONS = ['🤔', '😅', '🫣', '😬', '🫤', '🤨']

def _run_discord_bot(
    discord_token: str,
    checkpoint: str | None,
    lora: bool,
    temperature: float,
    small_model: bool,
    lancedb_path: str,
    clusters_json: str | None,
    urls_txt: str | None,
    loop_seconds: int,
    default_write_channel_str: str,
    write_channels: str,
    read_channels: str,
    guilds_filter_str: str | None):

    write_channels_set = set([m.strip() for m in write_channels.split(',')])
    read_channels_list = [m.strip() for m in read_channels.split(',')]
    guilds_filter = None if guilds_filter_str is None \
        else set([m.strip() for m in guilds_filter_str.split(',')])

    url_list: list[str] | None = None
    if urls_txt:
        with open(urls_txt, 'r') as f:
            your_text_data = f.read()
            url_list = your_text_data.split('\n')

    generator = TextGenerator(
        checkpoint=checkpoint,
        lora=lora,
        temperature=temperature,
        small_model=small_model,
        url_list=url_list,
        disable_print=False # TODO (Minor) If disabled, then can't see which Lance prompt is injected due to code structure
    )

    clusters = None
    if clusters_json:
        print(f'Loading clusters')
        with open(clusters_json, 'r') as f:
            clusters = json.load(f)

    print('Connecting to LanceDB')
    db = connect(lancedb_path)
    
    # Global state, minimize
    last_dm_time_by_user = {}
    natural_response_lock = asyncio.Lock()
    
    # TODO (Minor) Not tested with misconfigured intents
    intents = discord.Intents.default()
    intents.message_content = True # Needed for embeds
    intents.members = True # Necessary for caching members, otherwise only slow fetches. But we can just make our own cache technically.
    bot = commands.Bot(command_prefix='!', intents=intents)

    guild_id_to_default_write_channel: dict[int, discord.TextChannel] = {}

    # Crash the whole app if this fails
    @bot.event
    async def on_ready():  # pyright: ignore[reportUnusedFunction]

        # FOR TESTING
        #delete_last_checked_timestamp(db)
        #delete_last_reddit_fetch_timestamp(db)

        # Populate per-guild default write channel
        # If not found, currently will ignore/warn later on, but Discord should not be configured like this.
        for guild in bot.guilds:
            if guilds_filter is not None and guild.name not in guilds_filter:
                print(f'Skipping guild, not on guilds filter: {guild.name}')
                continue
            for ch in guild.text_channels:
                if ch.name == default_write_channel_str:
                    if ch.permissions_for(guild.me).send_messages:
                        print(f'Default write channel for {guild.name}: {ch.name}')
                        guild_id_to_default_write_channel[guild.id] = ch

        try_natural_response.start()

    @bot.event
    @swallow_exceptions(None)
    async def on_message(message: discord.Message):  # pyright: ignore[reportUnusedFunction]
        bot_user = get_bot_user()
        if bot_user.name == message.author.name: # Own messages does trigger this method
            return
        # Don't forget all messages trigger this
        if not (isinstance(message.channel, discord.DMChannel)):
            return
        
        sender_id = message.author.id
        now = time.time()
        last_time = last_dm_time_by_user.get(sender_id, 0)
        if now - last_time < 30:
            print(f'Rate limiting reaction for {message.author.name}')
            return
        last_dm_time_by_user[sender_id] = now
    
        await message.reply('Automatic message: hallow, i dont take dms')

    # Leverage the reconnect aspects of loop if Discord has issues
    @tasks.loop(seconds=loop_seconds)
    @swallow_exceptions(None)
    async def try_natural_response():
        if natural_response_lock.locked():
            print('Previous run still in progress, skipping this iteration.')
            return

        async with natural_response_lock:
            try_prefetch_all_subreddits(db, SUBREDDITS)
            bot_user = get_bot_user()

            # Reads only recent text from all possible channels and calls `handle_new_msgs`. 
            # If no new messages, calls `handle_no_new_msgs` for an alternative response, but do not call if this channel 
            # is not writeable. That would mean the bot is doing an unrelated monologue in the default write channel under the name of another channel,
            # which is completely confusing.
            #
            # Fetch count could be 100, but effectively 50 if 50 of the 100 are bot messages.
            # Convention: Use naive datetimes implicitly UTC. 

            for guild in bot.guilds:
                if guilds_filter is not None and guild.name not in guilds_filter:
                    print(f'Skipping guild, not on guilds filter: {guild.name}')
                    continue

                guild_name = guild.name
                print(f'Considering guild:', guild_name)
                for channel in guild.text_channels:
                    if channel.name in read_channels_list:
                        try:
                            if not channel.permissions_for(guild.me).read_message_history:
                                print(f"No permission to read message history in {guild_name}/{channel.name}")
                                continue
                            channel_key = get_channel_key(guild, channel)
                            start_utc = get_last_ran_timestamp(db, channel_key)
                            end_utc = standard_now()

                            print('Considering channel:', channel.name, 'start', start_utc, 'end', end_utc)
                            messages: list[discord.Message] = []

                            # If date range is large, fetch the most recent N messages, not the oldest N messages.
                            # This is not too obvious, use Discord.py's BEFORE mode, so it fetches N messages before the end date, 
                            # and then exclude messages before start manually, then reverse.  

                            # API recommends datetime with UTC TZ attached.
                            # Sanity check: In Lance, true instants are stored as long as server isn't moved to a different TZ, TZ always implicitly UTC.
                            # So the date range constraint here is comparing instants from Discord with instants from Lance, which is correct.

                            start_with_tz = start_utc.replace(tzinfo=timezone.utc) if start_utc is not None else None
                            end_with_tz = end_utc.replace(tzinfo=timezone.utc)
                            async for message in channel.history(
                                limit=LAST_NATURAL_MSGS_TO_PULL,
                                before=end_with_tz,
                                oldest_first=False):

                                # Not including bot's own messages due to terrible performance, and tendency to loop on its own BS 
                                if message.author.name != bot_user.name:
                                    if start_with_tz is not None and message.created_at < start_with_tz:
                                        #print(f'Excluding message using manual start date filter. created {message.created_at}, author {message.author.name}')
                                        pass
                                    else:
                                        print(f'Reading message. created {message.created_at}, author {message.author.name}')
                                        messages.append(message)

                            # Per channel, eagerly mark the last ran timestamp before the sending. 
                            # If uninteresting/irrelevant text doesn't send this time,
                            # it won't get a second attempt next time. 
                            # Cannot re-use last sent because it's not set if no messages sent.
                            channel_key = get_channel_key(guild, channel)
                            set_last_ran_timestamp(db, channel_key, end_utc)

                            if len(messages) >= 1:
                                messages.reverse()

                                chunks = chunk_whole_users(messages)
                                print(f'Handling new messages for {guild_name}/{channel.name}, chunks {len(chunks)}, full len {len(messages)}')

                                for chunk in chunks:

                                    not_contextualized = '\n'.join([await msg_to_str(msg, False, channel) for msg in chunk])
                                    not_contextualized_copy = not_contextualized

                                    contextualized = '\n'.join([await msg_to_str(msg, True, channel) for msg in chunk]) \
                                        + '\nI replied:'

                                    direct_mentions = set()
                                    mentionable = set()
                                    for msg in chunk:
                                        for mention in msg.mentions:
                                            mentionable.add(mention)
                                            direct_mentions.add(mention)
                                        mentionable.add(msg.author)

                                    has_direct_mention = mentions_bot(bot_user.name, direct_mentions)
                                    if has_direct_mention:
                                        print('Contains direct mention')

                                    not_contextualized = process_original_content_mentions2(not_contextualized, direct_mentions, bot_user.id)
                                    contextualized = process_original_content_mentions2(contextualized, direct_mentions, bot_user.id)

                                    print(f'Handling chunk, msg count {len(chunk)}')

                                    if not_contextualized is None or contextualized is None:
                                        print('Empty combined message, skipping chunk. This should only occur when the message is just the bot alias, pre-processed message:', not_contextualized_copy)
                                    else:
                                        print('[Mentionable]', [m.display_name for m in mentionable])
                                        print(f'[Direct mentions] {[m.display_name for m in direct_mentions]}')
                                        try:
                                            await handle_new_msgs(not_contextualized, contextualized, has_direct_mention, mentionable, channel, guild)
                                        except Exception as e:
                                            print(f'on_new_messages failed, going to next chunk. {e}')
                            else:
                                if channel.name in write_channels_set and channel.permissions_for(guild.me).send_messages:
                                    print(f'No new non-bot messages for {guild_name}/{channel.name}, trying alternative routine')
                                    try:
                                        await handle_no_new_msgs(channel, guild)
                                    except Exception as e:
                                        print(f'on_no_new_messages failed, going to next channel. {e}')
                                else:
                                    print(f'No new non-bot messages for {guild_name}/{channel.name}')

                        except Exception as e:
                            print(f'Error reading from {guild_name}/{channel.name}, skipping channel: {e}')
                            continue

    # Caller `try_natural_response` will handle exceptions
    async def handle_no_new_msgs(channel: discord.TextChannel, guild: discord.Guild):
        if random.random() < NEWS_PROBABILITY_OTHERWISE_CLUSTER:
            news_success = await try_send_news_response(channel, guild)
            if not news_success:
                await try_send_cluster_response(channel, guild)
        else:
            cluster_success = await try_send_cluster_response(channel, guild)
            if not cluster_success:
                await try_send_news_response(channel, guild)

    # Caller `try_natural_response` will handle exceptions
    async def handle_new_msgs(
            not_contextualized: str,
            contextualized: str,
            has_direct_mention: bool,
            mentionable: set[discord.User | discord.Member],
            channel: discord.TextChannel,
            guild: discord.Guild):

        channel_key = get_channel_key(guild, channel)
        # Rate limited for human responses changes the behaviour but doesn't completely disable responses
        rate_limited, _ = is_channel_rate_limited(db, channel_key, MONOLOGUE_INTERVAL_SECONDS)

        write_directly = should_write_directly(channel, guild, write_channels_set)
        default_write_channel = guild_id_to_default_write_channel.get(guild.id)

        channel_to_write: discord.TextChannel
        if not write_directly and default_write_channel is None:
            print(f'Misconfigured guild, no place to respond when reading {guild.name}/{channel.name}. Don\'t do this. Currently, this is a bit inefficient. Not responding.')
            return
        elif write_directly:
            channel_to_write = channel 
        else:
            channel_to_write = cast(discord.TextChannel, default_write_channel)

        bot_user = get_bot_user()

        print('\n\n[Contextualized input]', contextualized)
        print('\n\n[Non-contextualized input]', not_contextualized)

        response, score = generator.depth_beamish_completion_lance(
            contextualized,
            not_contextualized,
            db)
        is_irrelevant = score < NATURAL_RESPONSE_INTEREST_THRESHOLD
        if response is None or (not has_direct_mention and rate_limited and is_irrelevant):
            # If direct mention, then force respond
            # If not spamming, than no reason to not talk, think of it as a different kind of cluster response
            print(f'\n\n[Irrelevant, silent ignore] Similarity = {score}\n', response)
        else:
            elaborate: bool
            full_response: str
            if score >= NATURAL_RESPONSE_ELABORATION_THRESHOLD1:
                elaborate = True
                #tokens_approx = len(not_contextualized) // 3 
                #response2 = generator.generate_text(response, max(30, min(tokens_approx, 150)), False)
                # Commented out above after being unimpressed with more stupid looping WITHIN the elaboration
                response2 = generator.generate_text(response, 60, False)
                response3 = generator.generate_text(response2, 100, True)
                extension = response2 + response3
                # Read: get simple word percentage of extension in response
                m = 1.0 - get_simple_word_percentage_of_response_in_input(response, extension)
                print(f'[Elaborate] m={m}')
                if m < 0.65: # Max 35% repeated words
                    # Use higher threshold than STANDARD_ANTILOOP_MULT_MIN because 
                    # 1) Unlike similarity, no peers to compare to, binary decision 
                    # 2) Not elaborating is not weird
                    print('Rejected elaboration due to antiloop', m, response, extension)
                    full_response = response
                else:
                    full_response = response + extension
            else:
                elaborate = False
                full_response = response

            full_response = process_response_content_mentions(mentionable, full_response, bot_user.name)
            full_response = cast(str, generator.replace_urls(full_response))
            print('\n\n[Response] Channel', channel.name, ', Elaborate?', elaborate, ', Initial head score', score, \
                    '\n\n', response, '\n\n', full_response)

            # If irrelevant, than not actually responding to quote, then don't print quote
            if not write_directly and not is_irrelevant:
                # If reading from channel A then responding in B, this looks better
                #quote = contextualized[:min(320, len(contextualized) - len('I replied:'))]
                #await channel_to_write.send(f'```{quote}...```')
                # Disabling 320 cap and ..., confusing to read, and at the same time,
                # lowering the chunk size due to too many topics 
                quote = contextualized[:len(contextualized) - len('I replied:')]
                await channel_to_write.send(f'```{quote}```')
            await gradually_type(channel_to_write, full_response)

            # See [Last sent timestamp logic]
            channel_key = get_channel_key(guild, channel_to_write)
            set_last_sent_timestamp(db, channel_key, standard_now())
    
    @swallow_exceptions(False)
    async def try_send_news_response(channel: discord.TextChannel, guild: discord.Guild) -> bool:
        channel_key = get_channel_key(guild, channel)
        rate_limited, remaining = is_channel_rate_limited(db, channel_key, MONOLOGUE_INTERVAL_SECONDS)
        if rate_limited:
            print(f'[News] Rate limited for channel {channel.name}. Remaining seconds = {remaining}')
            return False

        chosen_subreddit = random.choice(SUBREDDITS)
        feed = get_subreddit_rows(db, chosen_subreddit)
        if feed is None or len(feed.entries) == 0:
            print(f'No rows for subreddit {chosen_subreddit}, skipping news.')
            return False

        random.shuffle(feed.entries)
        for entry in feed.entries[:NEWS_ATTEMPTS]:
            sent_channels = get_sent_channels(db, chosen_subreddit, entry.url) # Chose not to load sent channels as part of feed.entries, need reload
            if sent_channels is not None and channel_key in sent_channels:
                print(f'[News] Skipping, already sent to channel {channel_key}: {entry.url}')
                continue

            if entry.response is not None:
                news_message = f'{entry.url}\n{entry.response}'
                print(f'[News] Cached: {news_message}')
                await gradually_type(channel, news_message)
                set_last_sent_timestamp(db, channel_key, standard_now())
                add_sent_channel(db, chosen_subreddit, entry.url, channel_key)
                return True
            else:
                contextualized_title = contextualize_news(entry.title)
                print(f'[News] Analyzing: {contextualized_title}')
                news_response, similarity = generator.similarity_bank_completion_multi_lance(
                    contextualized_title,
                    entry.title,
                    db,
                    1,
                    EARLY_TERM_SIMILARITY_THRESHOLD
                )
                if news_response is not None and similarity > NEWS_INTEREST_THRESHOLD:
                    news_response = generator.replace_urls(news_response)
                    print(f'[News] Similarity={similarity}\n\n{news_response}')
                    news_message = f'{entry.url}\n{news_response}'
                    await gradually_type(channel, news_message)

                    set_last_sent_timestamp(db, channel_key, standard_now())
                    mark_url_with_response(db, chosen_subreddit, entry.url, news_response)
                    add_sent_channel(db, chosen_subreddit, entry.url, channel_key)
                    return True
                else:
                    print(f'[News] Not interested (similarity {similarity})')

        return False

    @swallow_exceptions(False)
    async def try_send_cluster_response(channel: discord.TextChannel, guild: discord.Guild) -> bool:
        if not clusters:
            return False

        channel_key = get_channel_key(guild, channel)
        rate_limited, remaining = is_channel_rate_limited(db, channel_key, MONOLOGUE_INTERVAL_SECONDS)
        if rate_limited:
            print(f'[Cluster] Rate limited for channel {channel.name}. Remaining seconds = {remaining}')
            return False

        cluster = random.choice(clusters)
        if len(cluster) <= 0:
            print('Unexpected empty cluster, giving up')
            return False

        upper = len(cluster) - CLUSTER_SENTENCE_COUNT
        if upper <= 0:
            sentences = cluster
        else:
            random_index = random.randint(0, upper)
            sentences = cluster[random_index:random_index + CLUSTER_SENTENCE_COUNT]
        combined = '. '.join(sentences) + '.'
        print(f'[Cluster subset] {combined}')

        response, _ = generator.similarity_bank_completion_multi(
            combined,
            combined,
            num_attempts=2,
            early_term_similarity_threshold=EARLY_TERM_SIMILARITY_THRESHOLD
        )
        if response is not None:
            response = cast(str, generator.replace_urls(response))

            # Type very long quote instantly to emulate copy paste
            await channel.send(f'```{combined}```')

            print(f'[Cluster response] len {len(response)}\n{response}')
            await gradually_type(channel, response)

            set_last_sent_timestamp(db, channel_key, standard_now())
            return True
        else:
            print('[Cluster] No relevant response')
            return False

    def get_bot_user() -> discord.ClientUser:
        if bot.user is None:
            raise Exception('Expected bot.user to be logged in')
        return bot.user

    print('Starting Discord bot...')
    bot.run(discord_token)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--clusters_json', type=str, default=None)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--small_model', action='store_true')
    parser.add_argument('--lancedb_path', type=str, default='./lancedb', help='Path to LanceDB database')
    parser.add_argument('--discord_token', type=str, required=True)
    parser.add_argument('--urls_txt', type=str, default=None)
    parser.add_argument('--loop_seconds', type=int, default=60)
    parser.add_argument('--default_write_channel', type=str, default='ai')
    parser.add_argument('--write_channels', type=str, default='ai')
    parser.add_argument('--read_channels', type=str, default='general, ai, infantry2-v2')
    parser.add_argument('--guilds_filter', type=str, default=None)
    args = parser.parse_args()

    _run_discord_bot(
        args.discord_token,
        checkpoint=args.checkpoint,
        lora=args.lora,
        temperature=args.temperature,
        small_model=args.small_model,
        lancedb_path=args.lancedb_path,
        clusters_json=args.clusters_json,
        urls_txt=args.urls_txt,
        loop_seconds=args.loop_seconds,
        default_write_channel_str=args.default_write_channel,
        write_channels=args.write_channels,
        read_channels=args.read_channels,
        guilds_filter_str=args.guilds_filter
    )
