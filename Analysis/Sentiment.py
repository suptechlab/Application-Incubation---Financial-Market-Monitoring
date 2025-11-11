import pandas as pd
from transformers import AutoTokenizer, pipeline
from tqdm import tqdm

class SentimentAnalyzer:
    def __init__(self, model_name='nlptown/bert-base-multilingual-uncased-sentiment'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.classifier = pipeline(task='sentiment-analysis', model=model_name, tokenizer=self.tokenizer)

    def convert_sentiment_label(self, label):
        if label in ('1 star', '2 stars'):
            return 'Negativo'
        elif label == '3 stars':
            return 'Neutral'
        elif label in ('4 stars', '5 stars'):
            return 'Positivo'
        else:
            return 'Unknown'  

    def analyze_sentiments(self, csv_file, text_column_name, output_file):
        df = pd.read_csv(csv_file)
        sentiment_labels = []

        for index, row in tqdm(df.iterrows(), total=len(df), desc="Processing Rows"):
            try:
                sentiment_label = self.convert_sentiment_label(self.classifier(row[text_column_name])[0]['label'])
            except Exception as e:
                print(f"Error for row {index}: {e}")
                sentiment_label = 'Error'  
            sentiment_labels.append(sentiment_label)

        df['sentiment'] = sentiment_labels
        df.to_csv(output_file, index=False)

