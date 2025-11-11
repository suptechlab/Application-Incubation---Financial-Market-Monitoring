from Text_processing import TextCleaner, preprocess_keywords, map_keywords, fill_banking_service
from Sentiment import SentimentAnalyzer
from Topics import TopicModelingPipeline
import pandas as pd


def tagging(infile,outfile):
    # Process text data using the TextCleaner class
    cleaner = TextCleaner()
    df = pd.read_csv(infile)
    df.drop_duplicates(inplace=True)
    processed_df = cleaner.text_process(df, 'contents')

    # Process keywords using the preprocess_keywords function
    kw_file = 'kw_category.csv'
    keyword_data, category_dict = preprocess_keywords(kw_file)

    # Map keywords to categories using the map_keywords function
    result_df = map_keywords(processed_df, category_dict)

    # Binarize keywords using the fill_banking_service function
    banking_service_file = 'banking_category.csv'
    final_result_df = fill_banking_service(result_df, banking_service_file)
    final_result_df['creation_date'] = pd.to_datetime(final_result_df['creation_date'])
    final_result_df.to_csv(outfile,index=False)

def sentiment(infile,outfile):
    # Assign sentiment tags to the posts
    sentiment_analyzer = SentimentAnalyzer()
    sentiment_analyzer.analyze_sentiments(infile,'contents',outfile)

def topic_modeling(input_csv, training_csv, text_csv):
    topic_pipeline = TopicModelingPipeline(input_csv=input_csv,
                                           training_csv=training_csv,
                                           text_csv=text_csv)
    # Topic classification and summarizer
    topic_pipeline.run_pipeline()

if __name__ == '__main__':
    tagging('merged_post.csv', 'tagged_post.csv')
    sentiment('tagged_post.csv', 'sentiment_post.csv')
    topic_modeling(input_csv='bcp_all.csv',
                   training_csv='bcp_training.csv',
                   text_csv='bcp_testset.csv')
