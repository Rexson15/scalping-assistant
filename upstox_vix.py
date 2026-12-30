from upstox_six import base,get,cache,quote,pd,date,DAY,START,END
folder=base/'india_vix'
key=quote('NSE_INDEX|India VIX',safe='')
def candles(interval,start,end):
    path=f'v3/historical-candle/{key}/{interval}/1/{end}/{start}'
    rows=cache(folder/f'{interval}_{start}_{end}.json.gz',lambda:get(path)['candles'])
    df=pd.DataFrame([z[:5] for z in rows],columns=['timestamp','open','high','low','close']).sort_values('timestamp')
    df['day']=df.timestamp.str[:10]
    return df
v=candles('days',START-7*DAY,END)
print(len(v),v.tail())
assert not v.day.duplicated().any()
v['prev_close']=v.close.shift()
v=v[v.day>=str(START)].drop(columns='timestamp').set_index('day')
v.to_csv(folder/'daily.csv')
p=pd.read_csv(base/'six_results/reentry_daily.csv',index_col='day')
j=p.join(v,how='left')
print('missing',j[j.close.isna()].index.tolist())
j.to_csv(folder/'vix_and_pnl.csv')
monthly=j.groupby(j.index.str[:7]).agg(sessions=('close','count'),mean_close=('close','mean'),min_close=('close','min'),max_close=('close','max'),last_close=('close','last'))
print(monthly.round(2))
monthly.to_csv(folder/'monthly.csv')
start=START
frames=[]
while start<=END:
    end=min(END,start+26*DAY)
    frames.append(candles('minutes',start,end))
    start=end+DAY
bars=pd.concat(frames)
bars=bars[bars.timestamp.str[11:16].between('09:15','15:29')]
assert not bars.timestamp.duplicated().any()
bars.to_csv(folder/'minutes.csv',index=False)
print(len(bars),bars.groupby('day').size().reindex(j.index).value_counts(dropna=False))
