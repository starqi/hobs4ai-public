import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('stopwords', quiet=False)
nltk.download('punkt', quiet=False) # Tokenizer
nltk.download('punkt_tab', quiet=False)

#DEPRECATED: This is stupid for domain-specific words, includes real words messages below
#nltk.download('wordnet', quiet=False) # Super dictionary from 1980s basically

stop_words = set(stopwords.words('english'))
custom_stops = {'like', 'really', 'get', 'go', 'know', 'think', 'come', 'could', 'would', 'should', 'may', 'well', 'also', 'much'}
stop_words.update(custom_stops)

#def get_real_words_percentage_from_text(text: str, _remove_stopwords: bool, append_output: list[str] | None = None) -> float:
#    if _remove_stopwords:
#        l = []
#        remove_stopwords(text, l)
#        return get_real_words_percentage(l, append_output)
#    else:
#        words = word_tokenize(text.lower())
#        filtered_words = [word for word in words if should_keep_nltk_word(word)]
#        return get_real_words_percentage(filtered_words, append_output)
#
#def get_real_words_percentage(filtered_words: list[str], append_output: list[str] | None = None) -> float:
#    """
#    Returns the percentage of real words present.
#    e.g. "qwhy staki yew do dis?" -> Nothing!
#
#    Args:
#        filtered_words: Preferably list output from `remove_stopwords`
#    Returns:
#        float: The percentage of real words in the input list.
#    """
#    if len(filtered_words) <= 0:
#        return 0.0
#
#    count = 0
#    for word in filtered_words:
#        if len(wordnet.synsets(word)) >= 1:
#            count += 1
#            if append_output is not None:
#                append_output.append(word)
#    return count / len(filtered_words)

def remove_stopwords(text: str, filtered_words_append_output: list[str] | None = None) -> str | None:
    
    #print('STOP WORDS BEFORE UPDATE', stop_words)
    #STOP WORDS BEFORE UPDATE {'shouldn', 'through', "aren't", 'both', "we're", 'wasn', 'do', "shouldn't", 'myself', 'after', "migh
    #tn't", 'for', 'when', "weren't", 'is', 'hasn', "she'll", 'to', 'where', 'am', "he's", "i've", "you're", 'doing', 'her', 'of', 
    #'won', 'it', 'such', 'are', 'shan', 'whom', 'can', 'don', "they'd", 'further', 'she', "he'd", 'he', "he'll", 'while', 'theirs'
    #, 'himself', 'with', 've', "i'll", 'ma', 'same', 'in', "i'm", 'who', 'ain', 'herself', 'me', 'ourselves', 'hers', 'y', "you've
    #", "she'd", 'during', "we've", 'that', 'd', 'these', 'more', 'just', "hadn't", 'other', 'their', 'yours', 'but', 'been', 'the'
    #, 'at', "i'd", 'this', 'off', "you'd", "doesn't", "don't", "haven't", 'out', "wasn't", 'some', 'any', 'up', "mustn't", "they'l
    #l", "couldn't", 'having', 'its', 'few', "hasn't", 'under', "you'll", 'how', 'most', 'didn', 'and', "shan't", 'have', 'than', "
    #it'd", 'should', 'isn', 'as', 'hadn', 'him', 'mightn', "isn't", 'against', 't', 'all', 'couldn', 'about', "we'd", 's', 'yourse
    #lf', 'a', 'too', "wouldn't", 'o', 'down', 'were', 'be', 'once', 'i', 'had', 'we', 'itself', 'haven', 're', 'wouldn', 'mustn', 
    #'they', 'did', 'my', "it's", 'then', 'what', 'being', 'not', "didn't", 'here', 'now', 'between', 'again', 'weren', 'his', 'so'
    #, "they've", 'on', 'which', 'if', 'by', 'them', "they're", 'aren', 'into', 'will', 'own', 'has', 'only', 'those', 'yourselves'
    #, 'above', 'very', 'because', 'no', 'there', 'nor', 'was', 'each', 'ours', 'm', 'doesn', 'why', 'our', 'below', 'you', "she's"
    #, 'your', 'an', 'themselves', "it'll", "needn't", 'does', "won't", 'over', "that'll", 'until', 'or', "we'll", 'from', 'needn',
    # "should've", 'll', 'before'}
    
    # Note: 
    # >>> word_tokenize("o'neal shouldn't you're can't pickle-ball, youtu.be,,,... , . https://www.com")
    # ["o'neal", 'should', "n't", 'you', "'re", 'ca', "n't", 'pickle-ball', ',', 'youtu.be', ',', ',', ',', '...', ',', '.', 'https', ':', '//www.com']
        
    words = word_tokenize(text.lower())
    filtered_words = [word for word in words 
                      if should_keep_nltk_word(word) and word not in stop_words]
    if len(filtered_words) <= 0:
        return None
    if filtered_words_append_output is not None:
        filtered_words_append_output += filtered_words
    return ' '.join(filtered_words)

def should_keep_nltk_word(word: str) -> bool:
    return re.match('^[^a-zA-Z0-9]+$', word) is None and (len(word) >= 4 or word.find("'") <= -1)
