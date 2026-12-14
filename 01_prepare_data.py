import argparse, json, hashlib
from pathlib import Path
import duckdb

p=argparse.ArgumentParser(); p.add_argument('--root',default='/content/drive/MyDrive/preference_expansion'); p.add_argument('--n',type=int,default=100); p.add_argument('--out',default='pilot_data'); a=p.parse_args()
root=Path(a.root)/'processed'; out=Path(a.out); out.mkdir(exist_ok=True)
con=duckdb.connect(); con.execute("SET memory_limit='4GB'")
rows={k:[] for k in ('train','validation','test')}
for ds in ('movielens','netflix'):
 for g in ('horror','drama','comedy','action'):
  e=root/'eligible_users'/f'{ds}_{g}_eligible.parquet'; r=root/'cleaned_ratings'/f'{ds}_cleaned_ratings.parquet'
  q=f'''WITH e AS (SELECT * FROM read_parquet(?) ORDER BY hash(user_id, 2027) LIMIT {a.n}),
  x AS (SELECT e.user_id,e.event_date,e.prior_genre_mean,e.prior_genre_count,r.rating,r.rating_date,r.is_{g} AS target
  FROM e JOIN read_parquet(?) r ON e.user_id=r.user_id WHERE r.rating_date<>e.event_date),
  agg AS (SELECT user_id,event_date,prior_genre_mean,prior_genre_count,
  avg(rating) FILTER(WHERE rating_date<event_date AND NOT target) AS other_mean,
  avg(rating) FILTER(WHERE rating_date<event_date AND target AND rating_date>=event_date-INTERVAL 90 DAY) AS recent_mean,
  avg(rating) FILTER(WHERE rating_date>event_date AND rating_date<=event_date+INTERVAL 180 DAY AND target) AS future_mean,
  count(*) FILTER(WHERE rating_date>event_date AND rating_date<=event_date+INTERVAL 180 DAY AND target) AS future_n,
  count(*) FILTER(WHERE rating_date>event_date AND rating_date<=event_date+INTERVAL 180 DAY) AS future_total
  FROM x GROUP BY ALL) SELECT * FROM agg WHERE future_n>=1'''
  for u,d,m,n,o,re,f,fn,ft in con.execute(q,[str(e),str(r)]).fetchall():
   # Same user always in same split, including across genres.
   h=int(hashlib.sha256(f'{ds}:{u}'.encode()).hexdigest(),16)%100
   split='train' if h<70 else 'validation' if h<85 else 'test'
   rows[split].append(dict(dataset=ds,user=str(u),genre=g,prior_mean=float(m),prior_n=int(n),other_mean=None if o is None else float(o),recent_mean=None if re is None else float(re),future_mean=float(f),future_share=fn/ft))
for k,v in rows.items():
 (out/f'{k}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in v)); print(k,len(v))
