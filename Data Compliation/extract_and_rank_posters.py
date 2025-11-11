import polars as pl
from functools import reduce
from collections import defaultdict

df = (pl.read_csv('posts.csv')
      .with_columns(pl.col('shares').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
      .with_columns(pl.col('likes').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
      .with_columns(pl.col('followers').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
      .with_columns(pl.col('friends').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
     )

areas = ['credito','cuentas','seguros','tarjetas','transferencias','comisiones']
filtered_df = df.filter(reduce(lambda x,y: x|y,[pl.col(area) for area in areas]))

df_unique_posts = df.unique(subset=['contents','poster','date'])
filtered_df_unique_posts = filtered_df.unique(subset=['contents','poster','date'])

retweets_df = (df_unique_posts
               .filter(pl.col('contents').str.slice(0,4)=='RT @')
               .group_by('contents')
               .agg(n_retweets=pl.col('poster').count())
              )

filtered_retweets_df = (filtered_df_unique_posts
                       .filter(pl.col('contents').str.slice(0,4)=='RT @')
                       .group_by('contents')
                       .agg(n_retweets=pl.col('poster').count())
                      )

posters_retweets: dict[str,int] = defaultdict(int)
posters_retweets_filtered: dict[str,int] = defaultdict(int)
posters_handle: dict[str,str] = {}

for tweet,retweets in retweets_df.to_numpy():
    original_tweet = ': '.join(tweet.split(': ')[1:])
    handle = tweet.split(': ')[0].split('@')[1]
    df_with_original_tweet = df_unique_posts.filter(pl.col('contents')==original_tweet)
    if len(df_with_original_tweet):
        poster = df_with_original_tweet['poster'][0]
        if posters_handle.get(handle) is not None and posters_handle[handle]!=handle:
            print(f'warning, multiple handles for retweet: {handle},{posters_handle[handle]}.') 
        posters_handle[poster] = handle
        posters_retweets[poster]+=retweets

for tweet,retweets in filtered_retweets_df.to_numpy():
    original_tweet = ': '.join(tweet.split(': ')[1:])
    df_with_original_tweet = filtered_df_unique_posts.filter(pl.col('contents')==original_tweet)
    if len(df_with_original_tweet):
        poster = df_with_original_tweet['poster'][0]
        posters_retweets_filtered[poster]+=retweets

posters_ls_df = df_unique_posts.group_by('poster').agg(n_all_posts=pl.col('likes').count(), 
                                                       followers=pl.col('followers').max(),
                                                       friends = pl.col('friends').max(),
                                                       urls_all_posts=pl.col('url').drop_nulls().unique().map_elements(lambda x: ','.join(x)),
                                                       all_likes=pl.col('likes').sum(),
                                                       all_shares=pl.col('shares').sum())

filtered_posters_ls_df = filtered_df_unique_posts.group_by('poster').agg(n_filtered_posts=pl.col('likes').count(), 
                                                                         urls_filtered_posts=pl.col('url').drop_nulls().unique().map_elements(lambda x: ','.join(x)),
                                                                         filtered_likes=pl.col('likes').sum(),
                                                                         filtered_shares=pl.col('shares').sum())

posters_ls_df = (posters_ls_df
                 .join(filtered_posters_ls_df,on='poster',how='left')
                 .fill_null(0)
                 .with_columns(followers=posters_ls_df[['followers','friends']].max(axis=1)).drop('friends')
                )

shares_per_post = dict(df
             .unique(subset=['contents','poster','date'])
             .group_by('contents')
             .agg(n_retweets=pl.col('platform').count()).sort(by='n_retweets',descending=True)
             .join(df
                   .unique(subset=['contents','poster','date'])
                   .group_by('contents').agg(pl.col('shares').sum()),
                   how='left',on='contents')
               .with_columns(total_interactions=pl.col('n_retweets')+pl.col('shares'))
                .select('contents','total_interactions')
                .to_numpy()
            )

url_to_text = dict(df[['url','contents']].to_numpy())

posters_df = (pl.DataFrame({'poster' : df['poster'].unique()})
              .with_columns(handle=pl.col('poster').map_dict(posters_handle),
                            n_retweets_all=pl.col('poster').map_dict(posters_retweets),
                            n_retweets_filtered=pl.col('poster').map_dict(posters_retweets_filtered)
                           )
              .join(posters_ls_df,on='poster',how='left')
              .fill_null(0)
              .with_columns(all_reactions=pl.col('n_retweets_all')+pl.col('all_shares')+pl.col('all_likes'))
              .with_columns(filtered_reactions=pl.col('n_retweets_filtered')+pl.col('filtered_shares')+pl.col('filtered_likes'))
              .sort('filtered_reactions',descending=True)
             )
posters_df = (posters_df
                     .with_columns(pl.col('urls_all_posts').map_elements(lambda x: ','.join(sorted([i for i in x.split(',') if url_to_text.get(i) is not None],key=lambda y: shares_per_post.get(url_to_text.get(y,'missing'),0),reverse=True)[:5])),
                                    pl.col('urls_filtered_posts').map_elements(lambda x: ','.join(sorted([i for i in x.split(',') if url_to_text.get(i) is not None],key=lambda y: shares_per_post.get(url_to_text.get(y,'missing'),0),reverse=True)[:5])))
                    )
posters_df.write_csv('PostersRankedByInteractions.csv')