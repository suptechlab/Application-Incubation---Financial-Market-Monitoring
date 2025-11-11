import polars as pl
from functools import reduce

df = (pl.read_csv('posts.csv')
      .with_columns(pl.col('shares').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
      .with_columns(pl.col('likes').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
      .with_columns(pl.col('followers').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
      .with_columns(pl.col('friends').fill_null("0.0").cast(pl.Float32).cast(pl.Int32))
     )

areas = ['credito','cuentas','seguros','tarjetas','transferencias','comisiones']
filtered_df = df.filter(reduce(lambda x,y: x|y,[pl.col(area) for area in areas]))

areas = ['credito','cuentas','seguros','tarjetas','transferencias','comisiones']

# Extract unique posts by removing retweets and counting their total interactions (retweets + shares)

contents_df = (df
             .unique(subset=['contents','poster','date'])
             .with_columns(pl.col('contents').map_elements(lambda x: ''.join(x.split(': ')[1:] if x[:4]=='RT @' else x)))
             .group_by('contents')
             .agg(n_retweets=pl.col('platform').count()).sort(by='n_retweets',descending=True)
             .join(df
                   .unique(subset=['contents','poster','date'])
                   .with_columns(pl.col('contents').map_elements(lambda x: ''.join(x.split(': ')[1:] if x[:4]=='RT @' else x)))
                   .group_by('contents').agg(pl.col('shares').sum()),
                   how='left',on='contents')
               .with_columns(total_interactions=pl.col('n_retweets')+pl.col('shares'))
             .join(df.with_columns(pl.col('contents').map_elements(lambda x: ''.join(x.split(': ')[1:] if x[:4]=='RT @' else x)))
                   .select('contents','service','other','channel','credito','cuentas','seguros','tarjetas','transferencias','comisiones','sentiment','type')
                   .unique(subset='contents'),how='left',on='contents')
               .with_columns(any_category=reduce(lambda x,y: x|y,[pl.col(area) for area in areas]))
               .filter(pl.col('contents').is_not_null())
            )

# adding original fields to posts

contents_df_to_add = df.with_columns(pl.col('contents').map_elements(lambda x: ''.join(x.split(': ')[1:] if x[:4]=='RT @' else x)),
                                     final_followers=pl.max_horizontal(pl.col('followers'),pl.col('friends')))

contents_df_to_add_pd = contents_df_to_add.to_pandas()
columns = """post_id
institution
contents
platform
followers
poster
url
friends
likes
date
month""".split('\n')
contents_df_to_add_pd = contents_df_to_add_pd.loc[contents_df_to_add_pd.groupby(['institution','contents'])['final_followers'].idxmax()][columns]

contents_df_to_add = pl.DataFrame(contents_df_to_add_pd)

new_contents_df = contents_df_to_add.join(contents_df,on=['contents'],how='left')
new_contents_df.sort('total_interactions',descending=True).write_csv('ContentsRankedByInteractions.csv')



