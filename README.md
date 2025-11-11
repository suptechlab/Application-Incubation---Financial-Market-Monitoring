# Object code overview

## Data compilation

- **json-to-csv.py**
  - _Description_: Converts JSONs into CSVs.
  - _Input_: {platform}-{institution}.json
  - _Output_: {platform}-{institution}.csv
- **add_rankings_by_interactions.py**
  - _Description_: Identify the unique posts by removing retweets and count the total interactions of each post as either retweets or shares.
  - _Input_: posts.csv
  - _Output_: ContentsRankedByInteractions.csv
- **extract_and_rank_posters.py**
  - _Description_: Extract list of unique posters and count the total number of interactions of each.
  - _Input_: posts.csv
  - _Output_: PostersRankedByInteractions.csv

## Analysis

- **Execution.py**
  - _Description_: Executes the Text_processing, Sentiment and Topics code
  - _Input_: merged_post.csv, bcp_training.csv, kw_category.csv, banking_category.csv
  - _Output_: topic_post.csv
- **Text_processing-py**
  - _Description_: Cleans up text data, creates tokenized text for further analysis and tags the posts with keywords.
  - _Input_: merged_post.csv
  - _Output_: not applicable
- **Sentiment.py**
  - _Description_: Assign sentiment labels to posts
  - _Input_: tagged_post.csv
  - _Output_: sentiment_post.csv
- **Topics.py**
  - _Description:_ Assigns topics to posts
  - _Input:_ bcp_all.csv, bcp_training.csv, bcp_testset.csv
  - _Output:_ bcp_topic_assigned.csv

###

## Formatting

- **Clean-v3.py**
  - _Description_: Cleans the posts and posters files; counts sentiments, tags and topics; formats data for the FNA Platform
  - _Input_
    - ContentsRankedByInteractionsAllColumns.csv
    - PostersRankedByInteractionsBanksAggregated.csv
    - topic-assigned-new.csv
    - topic-summary-new.csv
  - _Output_
    - posts.csv
    - sentiment-count.csv
    - sentiment-count-2.csv
    - sentiment-count-monthly.csv
    - tag-count.csv
    - tag-count-transposed.csv
    - tag-count-monthly.csv
    - topic-count.csv
    - topic-count-transposed.csv
    - topic-count-monthly.csv
    - topic-summaries.csv
    - posters.csv
    - institution-posters.csv
