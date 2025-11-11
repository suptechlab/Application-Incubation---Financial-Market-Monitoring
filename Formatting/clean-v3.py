# %% Setup
import codecs
import numpy as np
import pandas as pd
import os

output_dir = 'output'
filtered = False


# %% Define a function to assign vertex IDs
def assign_vertex_id(df, prefix, drop=True):
    df.reset_index(drop=drop, inplace=True)
    n = len(str(max(df.index) + 1))
    df['vertex_id'] = [prefix + str(i + 1).zfill(n) for i in df.index]
    df = df.set_index('vertex_id')
    return df


# %% Clean the posts dataframe
df = pd.read_csv('input/ContentsRankedByInteractionsAllColumns.csv')
df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
df = df.rename(columns={'n_retweets': 'retweets', 'total_interactions': 'interactions'})
df = df.drop(columns=['post_id', 'any_category'])
df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
df['sentiment'] = df['sentiment'].replace({'Unknown': 'Mix', 'Error': 'Mix'})
df['retweets'] = [x - 1 for x in df.retweets]
df['interactions'] = [x - 1 for x in df.interactions]


# %% Clean the topics dataframe
adf = pd.read_csv('input/topic-assigned-new.csv')
adf = adf[['institution', 'platform', 'poster', 'url', 'date', 'channel', 'topic_assignment']]
adf['date'] = pd.to_datetime(adf['date']).dt.tz_localize(None)
rep = {'Apple App Store': 'appstore', 'Google Play Store': 'playstore'}
adf['platform'] = adf['platform'].replace(rep)
adf = adf.rename(columns={'topic_assignment': 'topic'})


# %% Split and merge app stores and non-app stores separately then concat
xdf = df.query('platform in ["appstore", "playstore"]')
ydf = df.query('platform not in ["appstore", "playstore"]')
axdf = adf.query('platform in ["appstore", "playstore"]')
aydf = adf.query('platform not in ["appstore", "playstore"]')
xout = pd.merge(xdf, axdf, how='outer', on=['institution', 'platform', 'poster', 'date', 'channel'])
xout = xout.drop(columns='url_y').rename(columns={'url_x': 'url'})
yout = pd.merge(ydf, aydf, how='outer', on=['institution', 'platform', 'url', 'date', 'channel'])
yout = yout.drop(columns='poster_y').rename(columns={'poster_x': 'poster'})
df = pd.concat([xout, yout])


# %% Translate the topics to Spanish
bdf = pd.read_csv('input/topic-summary-new.csv')
dictt = (bdf[['topic_assignment', 'topic']]
         .rename(columns={'topic_assignment': 'topic_en', 'topic': 'topic_es'})
         .sort_values('topic_en', ignore_index=True)
         .drop_duplicates()
         .set_index('topic_en')['topic_es']
         .to_dict())
dictt['Problem with Yape'] = 'Problemas en el funcionamiento de Yape y/o Plin'
df['topic'] = df['topic'].replace(dictt)


# %% Assign a vertex ID by platform
df = df.sort_values(['platform', 'date'])
df['vertex_id'] = df.groupby('platform').cumcount() + 1
n = len(str(max(df.vertex_id)))
df['vertex_id'] = [x[0].upper() + str(y).zfill(n) for x, y in zip(df.platform, df.vertex_id)]
df['vertex_id'] = df['vertex_id'].replace({'P': 'G'})
df = df.set_index('vertex_id')

# v4: Filter only posts with a service tag
if (filtered):
    df = df.query('service.notnull()')

# Delete unnecessary variables
del adf, axdf, aydf, dictt, n, rep, xdf, xout, ydf, yout


# %% Sentiment counts
sdf = df.groupby(['institution', 'month', 'sentiment']).contents.count().reset_index()
sdf = sdf.rename(columns={'contents': 'sentiment_count'})
sdf = sdf.pivot(index=['institution', 'month'], columns='sentiment', values='sentiment_count')
sdf = sdf.fillna(0).reset_index()
sdf['type'] = 'sentiment_count'
sdf = assign_vertex_id(sdf, "S")

sdf2 = df.groupby(['institution', 'sentiment']).contents.count().reset_index()
sdf2 = sdf2.rename(columns={'contents': 'count'})
sdf2 = sdf2.pivot(index='institution', columns='sentiment', values='count')
sdf2 = sdf2.fillna(0).reset_index()
sdf2['type'] = 'sentiment_count'
sdf2 = assign_vertex_id(sdf2, "Z")

smdf = df.groupby(['institution', 'month', 'sentiment']).contents.count().reset_index()
smdf = smdf.rename(columns={'contents': 'count'})
smdf['share'] = smdf['count'] / smdf.groupby(['institution', 'month'])['count'].transform('sum')
smdf['percent'] = smdf['share'] * 100
smdf['type'] = 'sentiment_count'
smdf = assign_vertex_id(smdf, "S")


# %% Tag counts
tdf = []
for tag_type in ['service', 'other', 'channel']:
    ttdf = df.groupby(['institution', tag_type]).contents.count().reset_index()
    ttdf[tag_type] = ttdf[tag_type].str.split(', ')
    ttdf = ttdf.explode(tag_type)
    ttdf = ttdf.groupby(['institution', tag_type]).contents.sum().reset_index()
    ttdf = ttdf.rename(columns={tag_type: 'tags', 'contents': 'count'})
    ttdf = ttdf.pivot(index='tags', columns='institution', values='count')
    ttdf = ttdf.fillna(0).reset_index()
    ttdf['type'] = tag_type + '_tag_count'
    tdf.append(ttdf)
tdf = pd.concat(tdf)
tdf = assign_vertex_id(tdf, "T")

tdf2 = tdf.copy()
tdf2['all'] = tdf2.sum(axis=1, numeric_only=True)
tdf2.sort_values(['type', 'all'], ascending=[False, False], inplace=True)
tdf2 = assign_vertex_id(tdf2, "tag").infer_objects()
tdf3 = tdf2.drop(columns=['all', 'tags', 'type']).T
tdf3['type'] = 'tag_count_transposed'
tdf3 = assign_vertex_id(tdf3, "TT", drop=False)

tmdf = []
for tag_type in ['service', 'other', 'channel']:
    tmtdf = df.groupby(['institution', 'month', tag_type]).contents.count().reset_index()
    tmtdf[tag_type] = tmtdf[tag_type].str.split(', ')
    tmtdf = tmtdf.explode(tag_type)
    tmtdf = tmtdf.groupby(['institution', 'month', tag_type]).contents.sum().reset_index()
    tmtdf = tmtdf.rename(columns={tag_type: 'tags', 'contents': 'count'})
    tmtdf['type'] = tag_type + '_tag_count'
    tmdf.append(tmtdf)
tmdf = pd.concat(tmdf).reset_index(drop=True)
tmdf = assign_vertex_id(tmdf, "T")


# %% Topic counts
odf = df.groupby(['institution', 'topic']).contents.count().reset_index()
odf = odf.rename(columns={'contents': 'count'})
odf = odf.pivot(index='topic', columns='institution', values='count')
odf = odf.fillna(0).reset_index()
odf['type'] = 'topic_count'
odf = assign_vertex_id(odf, "O")

odf2 = odf.copy()
odf2['all'] = odf2.sum(axis=1, numeric_only=True)
odf2.sort_values('all', ascending=False, inplace=True)
odf2 = assign_vertex_id(odf2, "topic").infer_objects()
odf3 = odf2.drop(columns=['all', 'topic', 'type']).T
odf3['type'] = 'topic_count_transposed'
odf3 = assign_vertex_id(odf3, "OT", drop=False)

omdf = df.groupby(['institution', 'month', 'topic']).contents.count().reset_index()
omdf['type'] = 'topic_count'
omdf = omdf.rename(columns={'contents': 'count'})
omdf = omdf[omdf['topic'] != 'Anuncios'].reset_index(drop=True)
omdf['share'] = omdf['count'] / omdf.groupby(['institution', 'month'])['count'].transform('sum')
omdf['percent'] = omdf['share'] * 100
omdf = assign_vertex_id(omdf, "O")

bdf = (bdf[['institution', 'month', 'topic', 'summary']]
       .sort_values(['institution', 'month', 'topic']))
bdf = bdf[bdf['topic'] != 'Anuncios'].reset_index(drop=True)
bdf0 = bdf.copy()
bdf0['group'] = bdf0.index
bdf0['group_level'] = 0
bdf0 = bdf0[['group', 'group_level', 'institution', 'month', 'topic']]
bdf1 = (bdf.set_index(['institution', 'month', 'topic'], append=True)
        .apply(lambda x: x.str.split('\n').explode())
        .reset_index()
        .rename(columns={'level_0': 'group'}))
bdf1['topic'] = [str(x)[2:] for x in bdf1.summary]
bdf1['group_level'] = 1
bdf1 = bdf1[['group', 'group_level', 'institution', 'month', 'topic']]
tsdf = pd.concat([bdf0, bdf1]).sort_values(['group', 'group_level'])
tsdf = pd.merge(tsdf, omdf, how='left', on=['institution', 'month', 'topic'])
tsdf = tsdf.drop_duplicates()
tsdf['type'] = 'topic_summary'
tsdf = assign_vertex_id(tsdf, 'TS')


# %% Reformat posters
pdf = pd.read_csv('input/PostersRankedByInteractionsBanksAggregated.csv')
pdf = pdf.rename(columns={'n_retweets_all': 'all_retweets',
                          'n_retweets_filtered': 'filtered_retweets',
                          'n_all_posts': 'all_posts',
                          'n_filtered_posts': 'filtered_posts'})
pdf['handle'] = [np.nan if pd.isna(x) else '@' + x for x in pdf['handle']]
pdf['urls_all_posts'] = pdf['urls_all_posts'].replace({',': ', '}, regex=True)
pdf['urls_filtered_posts'] = pdf['urls_filtered_posts'].replace({',': ', '}, regex=True)

handles = ['@BcoFalabellaCo', '@bbva_peru', '@BCPComunica', '@interbank', '@ScotiabankPE']
institutions = ['banco-falabella', 'bbva', 'bcp', 'interbank', 'scotiabank']
idict = dict(zip(handles, institutions))
ipdf = pdf[pdf['handle'].isin(handles)].copy()
ipdf['institution'] = ipdf['handle'].map(idict)
ipdf = pd.merge(ipdf, sdf.groupby('institution')['Negativo'].sum(), on='institution')
ipdf['type'] = 'institution'
ipdf = assign_vertex_id(ipdf, "IP")

pdf = pdf[~pdf['handle'].isin(handles)].reset_index(drop=True)
pdf['type'] = 'non-institution'
pdf = assign_vertex_id(pdf, "P")


# %% Write output files
if not os.path.isdir(output_dir):
    os.mkdir(output_dir)

df.to_csv(output_dir + '/posts.csv')
sdf.to_csv(output_dir + '/sentiment-count.csv')
sdf2.to_csv(output_dir + '/sentiment-count-2.csv')
smdf.to_csv(output_dir + '/sentiment-count-monthly.csv')
tdf.to_csv(output_dir + '/tag-count.csv')
tdf3.to_csv(output_dir + '/tag-count-transposed.csv')
tmdf.to_csv(output_dir + '/tag-count-monthly.csv')
odf.to_csv(output_dir + '/topic-count.csv')
odf3.to_csv(output_dir + '/topic-count-transposed.csv')
omdf.to_csv(output_dir + '/topic-count-monthly.csv')
tsdf.to_csv(output_dir + '/topic-summaries.csv')
pdf.to_csv(output_dir + '/posters.csv')
ipdf.to_csv(output_dir + '/institution-posters.csv')

with codecs.open(output_dir + '/labels.txt', 'w', 'utf-8-sig') as text_file:
    for i, j in zip(tdf2.index, tdf2.tags):
        text_file.write('vertex.property.set -property ' + i + ' -label "' + j + '"\n')
    for i, j in zip(odf2.index, odf2.topic):
        text_file.write('vertex.property.set -property ' + i + ' -label "' + j + '"\n')


# %% Print variables to insert
for tag_type in ['service', 'other', 'channel']:
    print('\n' + tag_type.capitalize() + ' tags:')
    print(*tdf2[tdf2.type == tag_type + '_tag_count'].index, sep=',')
print('\nTopics:')
print(*odf2.index, sep=',')
