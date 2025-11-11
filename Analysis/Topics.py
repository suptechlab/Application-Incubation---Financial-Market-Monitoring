import pandas as pd
import gensim
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import RandomOverSampler
from summarizer import Summarizer
import time
import warnings
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import SnowballStemmer
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

class TopicModelingPipeline:
    def __init__(self, input_csv, training_csv, text_csv):
        self.df = pd.read_csv(input_csv)
        self.indf_training = pd.read_csv(training_csv)
        self.remaining_df = pd.read_csv(text_csv)


    def gensim_lda(self, num_topics):
        text_data = self.df['lemmatized_text']
        preprocessed_text = self.preprocess_text(text_data)
        
        dictionary = gensim.corpora.Dictionary(preprocessed_text)
        corpus = [dictionary.doc2bow(document) for document in preprocessed_text]
        lda_model = gensim.models.ldamodel.LdaModel(corpus, num_topics=num_topics)
        topic_distributions = lda_model.get_document_topics(corpus)
        top_words_per_topic = lda_model.print_topics()
        self.df['topic_modeled'] = [max(lda_model[doc], key=lambda item: item[1])[0] for doc in corpus]

        return self.df


    def topic_assignment(self):
        self.remaining_df = self.remaining_df.dropna(subset=['stemed_text'])
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(self.indf_training['stemed_text'].values.reshape(-1, 1), self.indf_training['ground_truth'])
        self.resampled_df = pd.DataFrame({'stemed_text': X_resampled.flatten(), 'ground_truth': y_resampled})
        train_data, test_data, train_labels, test_labels = train_test_split(self.resampled_df['stemed_text'], self.resampled_df['ground_truth'], test_size=0.2, random_state=42)
        word2vec_model = Word2Vec(sentences=train_data.apply(lambda x: x.split()), vector_size=100, window=5, min_count=1, workers=4)
        word_vectors = word2vec_model.wv
        vectorizer = TfidfVectorizer()
        X_train_tfidf = vectorizer.fit_transform(train_data)
        X_test_tfidf = vectorizer.transform(test_data)
        X_remaining_tfidf = vectorizer.transform(self.remaining_df['stemed_text'])
        svm_classifier = SVC(C=1, kernel='linear', gamma='scale')
        svm_classifier.fit(X_train_tfidf, train_labels)
        rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_classifier.fit(X_train_tfidf, train_labels)
        ensemble_classifier = VotingClassifier(estimators=[('svm', svm_classifier), ('rf', rf_classifier)], voting='hard')
        ensemble_classifier.fit(X_train_tfidf, train_labels)
        self.remaining_df['topic_assignment'] = ensemble_classifier.predict(X_remaining_tfidf)
        self.indf_training.rename(columns={'ground_truth':'topic_assignment'},inplace=True)
        outdf = pd.concat([self.indf_training, self.remaining_df], ignore_index=True)
        return outdf



    def run_pipeline(self):
        #num_topics = 5
        #self.df = self.gensim_lda(num_topics)

        # Topic Assignment
        final_results_df = self.topic_assignment()
        final_results_df.to_csv('bcp_topic_assigned.csv',index=False)


if __name__ == '__main__':
    pipeline = TopicModelingPipeline('bcp_all.csv', 'bcp_training.csv', 'bcp_testset.csv')
    pipeline.run_pipeline()