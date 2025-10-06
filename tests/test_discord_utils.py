import unittest
import random
import sys
from unittest.mock import Mock, MagicMock

# Mock the discord module 
sys.modules['discord'] = MagicMock()
sys.modules['discord.ext'] = MagicMock()

from src.data import TRAINING_ALIAS_TO_DISCORD_USERNAME
from src.util.discord_utils import (
    chunk_whole_users,
    process_original_content_mentions,
    process_response_content_mentions,
    get_training_alias_to_real_mention,
)

class TestDiscordUtils(unittest.TestCase):
    mock_user_mbx: Mock
    mock_user_starqi: Mock
    mock_user_unknown: Mock
    mock_user_burntdevil: Mock
    mock_bot_user: Mock
    mock_message: Mock
    mock_message2: Mock
    
    def __init__(self, methodName: str):
        super().__init__(methodName)
        random.seed(42)
        
        self.mock_user_mbx = Mock()
        self.mock_user_mbx.name = 'mbx'
        self.mock_user_mbx.id = 123456789
        
        self.mock_user_starqi = Mock()
        self.mock_user_starqi.name = 'starqi'
        self.mock_user_starqi.id = 987654321
        
        self.mock_user_unknown = Mock()
        self.mock_user_unknown.name = 'unknown_user'
        self.mock_user_unknown.id = 555555555
        
        self.mock_user_burntdevil = Mock()
        self.mock_user_burntdevil.name = 'burntdevil'
        self.mock_user_burntdevil.id = 777777777
        
        self.mock_bot_user = Mock()
        self.mock_bot_user.name = 'hobs4ai'
        self.mock_bot_user.id = 111111111
        
        self.mock_message = Mock()
        self.mock_message.content = "Hello <@123456789> and <@987654321>!"
        self.mock_message.mentions = [self.mock_user_mbx, self.mock_user_starqi]

        self.mock_message2 = Mock()
        self.mock_message2.content = "We are <@777777777> and <@555555555>, hi <@111111111>, fakeID <@999999999>"
        self.mock_message2.mentions = [self.mock_user_burntdevil, self.mock_user_unknown, self.mock_bot_user]

class TestProcessOriginalContentMentions(TestDiscordUtils):

    def test_known_unknown_bot_and_fake_id(self):
        """Notably, the removal of the bot ID itself because it is always tagged, and the fake ID remains"""
        result = process_original_content_mentions(self.mock_message2, self.mock_bot_user.id)
        self.assertEqual(result, "We are @BurntDevil and @unknown_user, hi , fakeID <@999999999>")
    
    def test_known_users_get_training_aliases(self):
        """Test that known Discord users get replaced with their training aliases"""
        result = process_original_content_mentions(self.mock_message)
        
        # mbx should become @mbx (from reverse mapping)
        # starqi should become @starqi
        expected = "Hello @mbx and @starqi!"
        self.assertEqual(result, expected)
    
    def test_unknown_users_keep_discord_names(self):
        """Test that unknown Discord users keep their Discord names with @ prefix"""
        self.mock_message.content = "Hello <@555555555>!"
        self.mock_message.mentions = [self.mock_user_unknown]
        
        result = process_original_content_mentions(self.mock_message)
        
        expected = "Hello @unknown_user!"
        self.assertEqual(result, expected)
    
    def test_mixed_known_and_unknown_users(self):
        """Test message with both known and unknown users"""
        self.mock_message.content = "Hello <@123456789> and <@555555555>!"
        self.mock_message.mentions = [self.mock_user_mbx, self.mock_user_unknown]
        
        result = process_original_content_mentions(self.mock_message)
        
        expected = "Hello @mbx and @unknown_user!"
        self.assertEqual(result, expected)
    
    def test_no_mentions(self):
        """Test message with no mentions remains unchanged"""
        self.mock_message.content = "Hello everyone!"
        self.mock_message.mentions = []
        
        result = process_original_content_mentions(self.mock_message)
        
        expected = "Hello everyone!"
        self.assertEqual(result, expected)

class TestGetTrainingAliasToRealMention(TestDiscordUtils):
    
    def test_known_user_gets_correct_mapping_with_dupes(self):
        """Test that known users get mapped to their actual Discord IDs, handling duplicates"""
        mentions = set([self.mock_user_mbx, self.mock_user_starqi])
        result = get_training_alias_to_real_mention(mentions, self.mock_bot_user.name)
        expected_mappings = {
            '@Móglaí Bap': '<@123456789>',          # mbx's ID
            '@mbx': '<@123456789>',                 # mbx's ID
            '@starqi': '<@987654321>',              # starqi's ID
            '@Ellsworth M Toohey': '<@987654321>',  # starqi's ID
        }
        
        result_dict = dict(result)
        for alias, expected_mention in expected_mappings.items():
            self.assertEqual(result_dict[alias], expected_mention)
    
    def test_unknown_aliases_get_random_mentions(self):
        """All aliases should map to the unknown user's ID since it's the only one available"""
        mentions = set([self.mock_user_unknown])
        result = get_training_alias_to_real_mention(mentions, self.mock_bot_user.name)
        result_dict = dict(result)
        for alias in TRAINING_ALIAS_TO_DISCORD_USERNAME.keys():
            self.assertEqual(result_dict[alias], '<@555555555>')

    def test_bot_user_excluded_from_mentions(self):
        """Test that bot user is excluded from mention mappings"""
        mentions = set([self.mock_user_mbx, self.mock_bot_user])
        result = get_training_alias_to_real_mention(mentions, self.mock_bot_user.name)
        # Should only map to mbx, not the bot
        result_dict = dict(result)
        for alias, mention in result_dict.items():
            self.assertEqual(mention, '<@123456789>')
    
    def test_empty_mentions_returns_empty_list(self):
        """Test that empty mentions list returns empty mapping"""
        mentions = set()
        result = get_training_alias_to_real_mention(mentions, self.mock_bot_user.name)
        self.assertEqual(result, [])
    
    def test_only_bot_mentioned_returns_empty_list(self):
        """Test that mentioning only the bot returns empty mapping"""
        mentions = set([self.mock_bot_user])
        result = get_training_alias_to_real_mention(mentions, self.mock_bot_user.name)
        self.assertEqual(result, [])

class TestChunkWholeUser(unittest.TestCase):

    def test_whole_convo_within_limit(self):
        msgs = []

        m = Mock(); m.content = 'aaa1'; m.author.name = 'a'; msgs.append(m)
        m = Mock(); m.content = 'bbb1'; m.author.name = 'b'; msgs.append(m)
        m = Mock(); m.content = 'bbb2'; m.author.name = 'b'; msgs.append(m)
        m = Mock(); m.content = 'bbb3'; m.author.name = 'b'; msgs.append(m)
        m = Mock(); m.content = 'ccc1'; m.author.name = 'c'; msgs.append(m)
        m = Mock(); m.content = 'ddd1'; m.author.name = 'd'; msgs.append(m)
        m = Mock(); m.content = 'aaa4'; m.author.name = 'a'; msgs.append(m)

        chunks = chunk_whole_users(msgs)
        self.assertEqual(1, len(chunks))
        self.assertEqual(len(msgs), len([m for c in chunks for m in c]))

    def test_empty_messages_list(self):
        msgs = []
        chunks = chunk_whole_users(msgs)
        self.assertEqual([], chunks)

    def test_zero_chunk_char_len(self):
        msgs = []
        m = Mock(); m.content = 'test'; m.author.name = 'user'; msgs.append(m)
        chunks = chunk_whole_users(msgs, chunk_char_len=0)
        self.assertEqual([], chunks)

    def test_single_message(self):
        msgs = []
        m = Mock(); m.content = 'hello world'; m.author.name = 'user'; msgs.append(m)
        chunks = chunk_whole_users(msgs)
        self.assertEqual(1, len(chunks))
        self.assertEqual(1, len(chunks[0]))
        self.assertEqual('hello world', chunks[0][0].content)

    def test_chunk_size_limit_but_same_user(self):
        msgs = []
        m = Mock(); m.content = 'x' * 100; m.author.name = 'user'; msgs.append(m)
        m = Mock(); m.content = 'y' * 100; m.author.name = 'user'; msgs.append(m)
        m = Mock(); m.content = 'z' * 100; m.author.name = 'user'; msgs.append(m)
        chunks = chunk_whole_users(msgs, chunk_char_len=120)
        self.assertEqual(1, len(chunks))
        self.assertEqual(3, len(chunks[0]))

    def test_user2_not_split(self):
        msgs = []
        m = Mock(); m.content = 'a'; m.author.name = 'user1'; msgs.append(m)
        m = Mock(); m.content = 'b'; m.author.name = 'user1'; msgs.append(m)
        m = Mock(); m.content = 'x' * 100; m.author.name = 'user2'; msgs.append(m)
        m = Mock(); m.content = 'y' * 100; m.author.name = 'user2'; msgs.append(m)
        m = Mock(); m.content = 'c'; m.author.name = 'user3'; msgs.append(m)
        chunks = chunk_whole_users(msgs, chunk_char_len=120)
        self.assertEqual(2, len(chunks))
        self.assertEqual(4, len(chunks[0]))
        self.assertEqual(1, len(chunks[1]))

    def test_edge_case_chunk_size_boundaries(self):
        msgs = []
        m = Mock(); m.content = 'x' * 100; m.author.name = 'user'; msgs.append(m)
        m = Mock(); m.content = 'y'; m.author.name = 'fffffff'; msgs.append(m)
        chunks = chunk_whole_users(msgs, chunk_char_len=100)
        self.assertEqual(2, len(chunks))

    def test_empty_message_content(self):
        msgs = []
        m = Mock(); m.content = ''; m.author.name = 'user1'; msgs.append(m)
        m = Mock(); m.content = ''; m.author.name = 'user2'; msgs.append(m)
        m = Mock(); m.content = ''; m.author.name = 'user3'; msgs.append(m)
        chunks = chunk_whole_users(msgs, chunk_char_len=1)
        self.assertEqual(1, len(chunks))
        self.assertEqual(3, len(chunks[0]))

    def test_actual_chunking(self):
        msgs = []
        m = Mock(); m.content = 'x' * 100; m.author.name = 'user1'; msgs.append(m)
        m = Mock(); m.content = 'y' * 100; m.author.name = 'user1'; msgs.append(m)
        m = Mock(); m.content = 'z' * 100; m.author.name = 'user2'; msgs.append(m)
        m = Mock(); m.content = 'w' * 100; m.author.name = 'user2'; msgs.append(m)
        chunks = chunk_whole_users(msgs, chunk_char_len=150)
        self.assertEqual(2, len(chunks))
        self.assertEqual(2, len(chunks[0]))
        self.assertEqual(2, len(chunks[1]))
        self.assertEqual('user1', chunks[0][0].author.name)
        self.assertEqual('user2', chunks[1][0].author.name)

class TestProcessResponseContentMentions(TestDiscordUtils):
    
    def test_known_alias_replacement(self):
        """Test that known training aliases get replaced with correct Discord mentions"""
        mentions = set([self.mock_user_mbx, self.mock_user_starqi])
        bot_response = "Hello @Móglaí Bap and @starqi, how are you?"
        
        result = process_response_content_mentions(mentions, bot_response, self.mock_bot_user.name)
        
        expected = "Hello <@123456789> and <@987654321>, how are you?"
        self.assertEqual(result, expected)

    def test_unknown_alias_gets_random_mention(self):
        """Test that unknown aliases get mapped to random available mentions"""
        mentions = set([self.mock_user_unknown])
        bot_response = "Hello @Móglaí Bap"  # Known alias but user not mentioned
        
        result = process_response_content_mentions(mentions, bot_response, self.mock_bot_user.name)
        
        # Should map to the unknown user since it's the only one available
        expected = "Hello <@555555555>"
        self.assertEqual(result, expected)
    
    def test_multiple_same_alias_replacement(self):
        """Test that multiple instances of the same alias are all replaced"""
        mentions = set([self.mock_user_mbx])
        bot_response = "@mbx said hello to @mbx again"
        
        result = process_response_content_mentions(mentions, bot_response, self.mock_bot_user.name)
        
        expected = "<@123456789> said hello to <@123456789> again"
        self.assertEqual(result, expected)
    
    def test_no_aliases_in_response(self):
        """Test that responses without training aliases remain unchanged"""
        mentions = set([self.mock_user_mbx])
        bot_response = "Hello everyone, how are you doing today?"
        
        result = process_response_content_mentions(mentions, bot_response, self.mock_bot_user.name)
        
        expected = "Hello everyone, how are you doing today?"
        self.assertEqual(result, expected)
    
    def test_empty_mentions_no_replacement(self):
        """Test that empty mentions list results in no replacements"""
        mentions = set()
        bot_response = "Hello @Móglaí Bap and @starqi"
        
        result = process_response_content_mentions(mentions, bot_response, self.mock_bot_user.name)
        
        # Should remain unchanged since no mentions to map to
        expected = "Hello @Móglaí Bap and @starqi"
        self.assertEqual(result, expected)

if __name__ == '__main__':
    unittest.main(verbosity=2)
