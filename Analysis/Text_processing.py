import pandas as pd
import re
from nltk.stem import SnowballStemmer
from unidecode import unidecode
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Text Processing Class
class TextCleaner:
    def __init__(self, language='spanish'):
        self.stemmer = SnowballStemmer(language)
        self.lemmatizer = WordNetLemmatizer()

    def remove_special_characters(self, text):
        text_no_accent = unidecode(text)
        text_no_special = re.sub(r'https?:\/\/\S+', '', text_no_accent)
        text_no_special = re.sub(r'#\w+', '', text_no_special)
        text_no_special = re.sub(r'[^a-zA-Z\s]', '', text_no_special)
        return text_no_special

    def tokenize_text(self, text):
        if isinstance(text, str):
            text_lower = text.lower()
            text_no_special = self.remove_special_characters(text_lower)
            words = word_tokenize(text_no_special, language='spanish')
            stop_words = set(stopwords.words('spanish'))
            words = [word for word in words if word not in stop_words]
            return ' '.join(words)
        else:
            return str(text)

    def stem_words(self, text):
        words = word_tokenize(text, language='spanish')
        stemmed_words = [self.stemmer.stem(unidecode(word)) for word in words]
        return ' '.join(stemmed_words)

    def lemmatize_words(self, text):
        words = word_tokenize(text, language='spanish')
        lemmatized_words = [self.lemmatizer.lemmatize(unidecode(word)) for word in words]
        return ' '.join(lemmatized_words)

    def text_process(self, indf, text_col):
        indf['text_no_stopwords'] = indf[text_col].apply(self.tokenize_text)
        indf['stemed_text'] = indf['text_no_stopwords'].apply(self.stem_words)
        indf['lemmatized_text'] = indf['stemed_text'].apply(self.lemmatize_words)
        return indf

# Keyword Processing Functions

def stem_and_lowercase(x, stemmer):
    if isinstance(x, str):
        tokens = x.split(',')
        lemmatized_tokens = [stemmer.stem(unidecode(token.strip().lower())) for token in tokens]
        return list(set(lemmatized_tokens))
    elif isinstance(x, list):
        lemmatized_list = [stemmer.stem(unidecode(str(s).strip().lower())) for s in x]
        return list(set(lemmatized_list))
    else:
        return []

def preprocess_keywords(kw_file):
    kw = pd.read_csv(kw_file)
    stemmer = SnowballStemmer("spanish")
    kw['category_kw_stemmed'] = kw['category_kw'].apply(lambda x: stem_and_lowercase(x, stemmer))
    
    categories = kw['category'].unique()
    category_dicts_stemmed = {category: kw[kw['category'] == category].set_index('category_name')['category_kw_stemmed'].to_dict() for category in categories}
    
    return kw, category_dicts_stemmed

def map_keywords(indf, category_dict):
    for category, keywords in category_dict.items():
        def map_kw(contents):
            matching_categories = set()
            for keyword in keywords:
                pattern = r'\b' + re.escape(keyword) + r'\b'
                if re.search(pattern, contents, re.IGNORECASE):
                    matching_categories.add(category)
            return ', '.join(matching_categories)
        
        indf[category] = indf['stemed_text'].apply(map_kw)
    
    return indf

# Binarization Function

def fill_banking_service(indf, banking_service_file):
    banking_service = pd.read_csv(banking_service_file)
    banking_service_dict = banking_service.set_index('banking_services')['category'].to_dict()

    for var_name, keywords in banking_service_dict.items():
        keywords_list = keywords.split(', ')
        indf[var_name] = indf['service'].apply(lambda x: any(keyword in x for keyword in keywords_list))

    return indf

