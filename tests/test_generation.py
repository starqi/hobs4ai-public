from typing import cast
import unittest
from unittest.mock import patch
from src.util.generation import TextGenerator

class TestTextGeneratorURLReplacement(unittest.TestCase):

    generator: TextGenerator
    test_urls: list[str]
    
    def __init__(self, methodName: str):
        super().__init__(methodName)

        self.test_urls = [
            'https://www.youtube.com/watch?v=test1',
            'https://www.youtube.com/watch?v=test2', 
            'https://www.reddit.com/r/redditabcdefg',
            'https://www.google.com/search?q=test',
            'https://github.com/user/repo'
        ]
        
        self.generator = self._make_mocked_textgen(self.test_urls)

    def _make_mocked_textgen(self, urls: list[str]) -> TextGenerator:
        """Replace constructor with empty func and use special test constructor instead"""
        with patch.object(TextGenerator, '__init__', lambda *args, **kwargs: None):  # pyright: ignore[reportUnknownLambdaType]
            generator = TextGenerator(None)
            generator.init_for_tests(urls)
        return generator
    
    def test_replace_urls_with_same_domain_preference(self):
        text = "Check out this video: https://www.youtube.com/watch?v=fakevideo123"
        result = cast(str, self.generator.replace_urls(text))
        self.assertTrue(result.startswith("Check out this video: https://www.youtube.com/watch?v=test"))
    
    def test_replace_multiple_urls(self):
        text = "Visit https://www.youtube.com/fake and https://www.reddit.com/fake"
        result = cast(str, self.generator.replace_urls(text))
        self.assertNotIn('fake', result)
        self.assertIn('redditabcdefg', result)
        self.assertIn('v=test', result)
    
    def test_replace_url_different_domain_fallback(self):
        text = "Check out https://www.example.com/some/fake/path"
        result = cast(str, self.generator.replace_urls(text))
        self.assertNotIn('example.com', result)
        self.assertTrue(any(url in result for url in self.test_urls))

    def test_no_urls_in_text(self):
        text = "This is just regular text with no URLs."
        result = self.generator.replace_urls(text)
        self.assertEqual(text, result)
    
    def test_empty_url_list(self):
        generator = self._make_mocked_textgen([])
        text = "Check out https://www.example.com/fake"
        result = generator.replace_urls(text)
        self.assertEqual(text, result)
    
    def test_malformed_urls_handled_gracefully(self):
        text = "Visit https://malformed..url..com/path"
        result = cast(str, self.generator.replace_urls(text))
        self.assertNotIn('malformed..url..com', result)
        self.assertTrue(any(url in result for url in self.test_urls))
    
    def test_https_and_http_urls_both_replaced(self):
        text = "HTTP: http://www.example.com/fake HTTPS: https://www.example.com/fake"
        result = cast(str, self.generator.replace_urls(text))
        
        self.assertNotIn('example.com', result)
        index1 = result.find('http')
        self.assertTrue(index1 >= 0)
        index2 = result.find('http', index1 + 1)
        self.assertTrue(index2 >= 0)

    def test_glued_urls(self):
        # NOTE if www.github, this will fail because of simple netloc approach, don't care
        text = 'Herearesomelinkshttp://github.com/woohttps://github.com/moo&a=123%3%4.'
        result = cast(str, self.generator.replace_urls(text))
        self.assertEqual(result, 'Herearesomelinkshttps://github.com/user/repohttps://github.com/user/repo.')

    def test_no_space_punctuation_separated_urls(self):
        text = ';http://github.com/woo...https://github.com/moo&a=123%3%4,https://www.google.com/roar?aaaaq=f;'
        result = cast(str, self.generator.replace_urls(text))
        self.assertEqual(result, ';https://github.com/user/repo...https://github.com/user/repo,https://www.google.com/search?q=test;')

if __name__ == '__main__':
    unittest.main()
