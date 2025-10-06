import unittest
from src.tools.extract_urls import extract_urls

class TestExtractUrls(unittest.TestCase):
    def test_single_http_url(self):
        text = "Visit http://example.com for more info."
        expected = ["http://example.com"]
        self.assertEqual(extract_urls(text), expected)

    def test_single_https_url(self):
        text = "Check https://example.com."
        expected = ["https://example.com"]
        self.assertEqual(extract_urls(text), expected)

    def test_multiple_urls(self):
        text = "Go to https://site1.com and http://site2.org"
        expected = ["https://site1.com", "http://site2.org"]
        self.assertEqual(extract_urls(text), expected)

    def test_www_url(self):
        text = "Visit www.example.com"
        expected = ["www.example.com"]
        self.assertEqual(extract_urls(text), expected)

    def test_urls_with_trailing_punctuation(self):
        text = "Sites: https://a.com, http://b.org! www.c.net."
        expected = ["https://a.com", "http://b.org", "www.c.net"]
        self.assertEqual(extract_urls(text), expected)

    def test_glued_urls(self):
        text = "Glued: https://www.comhttp://okwww.hello"
        expected = ["https://www.com", "http://ok", "www.hello"]
        self.assertEqual(extract_urls(text), expected)

    def test_no_urls(self):
        text = "No URLs here, just text."
        expected = []
        self.assertEqual(extract_urls(text), expected)

    def test_case_insensitive(self):
        text = "HTTPS://EXAMPLE.COM"
        expected = ["HTTPS://EXAMPLE.COM"]
        self.assertEqual(extract_urls(text), expected)

    def test_url_with_path_and_query(self):
        text = "Link: https://example.com/path?query=1"
        expected = ["https://example.com/path?query=1"]
        self.assertEqual(extract_urls(text), expected)

if __name__ == '__main__':
    unittest.main()
