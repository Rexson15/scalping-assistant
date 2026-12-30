import csv
from pathlib import Path
p=Path('data/comparison_1l')
def read(n):return list(csv.DictReader((p/(n+'.csv')).open()))
s='<meta charset=utf-8><title>Kingmaker | Daily comparison</title><style>body{font:15px system-ui;background:#f4f7fb;color:#153351;margin:4%}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #ddd}th{background:#153351;color:white;position:sticky;top:0}small{color:#657587}b{color:#ab3434}strong{color:#137454}</style><h1>Kingmaker · ₹1 lakh per strategy</h1>November and December 2026 · Historical candle simulation · Net INR after fees and 0.25% adverse slippage per side. Counts in parentheses. A dash means no trade.'
for m,title in zip(['Original','Once','Single'],['Original rules','One entry per index per day','One trade per day across both indices']):
 s+='<h2>'+title+'</h2><table><tr><th>Date<th>C11<th>T10<th>P6-R'
 for row in read('daily')+ [None]:
  s+='<tr><td>'+(row['Date'] if row else 'TOTAL')
  for a in ['C11','T10','P6-R']:
   k=m+' '+a
   v,c=(float(row[k]),int(row[k+' count'])) if row else (sum(float(r[k]) for r in read('daily')),sum(int(r[k+' count']) for r in read('daily')))
   tag='strong' if v>0 else 'b'
   s+='<td>'+(f'<{tag}>{v:,.2f}</{tag}> <small>({c})</small>' if c else '—')
 s+='</table>'
(p/'comparison.html').write_text(s,encoding='utf8')
