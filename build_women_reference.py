"""Rebuild from the 20 exact competition records recovered from the original Opta metadata.
Only the fields used by the app are retained; not a copy of the full 159-league JSON.
"""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
# Exact recovered Opta league names, ratings, ranks and IDs; no estimated ratings.
RECORDS=[
('Australia A-League Women','Australian A-League Women','Australia',68.727256391,17,'9p3nnxhdjahfn8qswpzy8oyc3'),
('Brazil Brasileiro Women','Brasileiro Feminino A1','Brazil',74.8991134754,8,'8n9w0n3i9kk05echhtmstn6o9'),
('Canada Northern Super League','Canadian Northern Super League','Canada',70.7061807267,13,'9q5tcfz0w9ku2xq49c0df48b8'),
('Denmark A-Liga Women','Danish Kvindeliga Women','Denmark',69.9869449539,14,'d9dzk2ucvzhl71uc5cznrf834'),
("England Barclays Women's Super League","English Women's Super League",'England',87.0368729601,2,'6vq8j5p3av14nr3iuyi4okhjt'),
('England Barclays Womens Super League 2','English WSL 2','England',74.3879208757,9,'auz7gkeiln0z436qfrijl4ve7'),
('France Première Ligue','French Feminine Première Ligue','France',76.0673514025,7,'2aso72utuctat2ecs6nahjss6'),
('Germany Frauen Bundesliga',"German Women's Bundesliga",'Germany',82.3740618475,3,'2z7257m7hj58zuxcjrsg4erzc'),
('Italy Serie A Women','Italian Serie A Women','Italy',78.5276963895,5,'81txfenlgw75nq3u2nfdkj92o'),
('Japan WE League','Japanese WE League','Japan',69.2247913485,15,'3n5046abeu3x482ds3jwda238'),
('Mexico Liga MX Femenil','Liga MX Femenil','Mexico',72.6712533939,10,'7ut48s80k421xixh6ev5i6h62'),
('Netherlands Eredivisie Women','Dutch Eredivisie Women','Netherlands',71.2759053117,12,'agpweohvn9tugnyl6ry4rhivp'),
('Norway Toppserien','Norwegian Toppserien','Norway',67.5911072453,20,'g07gz8hviwcx96ztpnsgn8er'),
('Portugal 1a Divisão Women','Portuguese 1a Divisao Women','Portugal',71.4488677953,11,'cz6kj2bfx1er2sbtoi4v044rb'),
('Scotland SWPL 1','Scottish SWPL 1','Scotland',62.6428007714,30,'cydr5rltozch9qnzjurt1r7d9'),
('Spain Liga F','Primera División Femenina','Spain',79.5217945908,4,'5k620c7y6dlbmcm88dt3eb7t'),
('Sweden Damallsvenskan','Swedish Damallsvenskan','Sweden',78.413289099,6,'1xeblbv1u1bbtoedqfuefqky8'),
('Sweden Elitettan','Elitettan','Sweden',61.7258241353,34,'4rzeqahs7097s4lm8haoao9gm'),
('United States NWSL','National Womens Soccer League','USA',87.3264943346,1,'djkvh1luqdkdixpoe653lzixg'),
('United States USL Super League','USL Super League','USA',68.2850773857,18,'a04no7mzejf9acrxgg10eryms'),
]
COLS=['Wyscout competition (season removed)','leagueName','countryName','seasonAverageRating','globalRank','leagueId']
SEASON=re.compile(r'\s+\d{4}(?:-\d{2,4})?$')
def jenks(values,k):
    a=np.sort(np.asarray(values,dtype=float)); n=len(a)
    dp=np.full((k+1,n+1),np.inf); dp[0,0]=0; prev=np.zeros((k+1,n+1),int)
    for g in range(1,k+1):
        for j in range(g,n+1):
            for i in range(g-1,j):
                v=a[i:j]; cost=dp[g-1,i]+((v-v.mean())**2).sum()
                if cost<dp[g,j]: dp[g,j],prev[g,j]=cost,i
    groups=[]; j=n
    for g in range(k,0,-1):
        i=prev[g,j];groups.insert(0,a[i:j]);j=i
    gvf=1-dp[k,n]/((a-a.mean())**2).sum()
    return groups,gvf

def build(csv):
    comp=pd.DataFrame(RECORDS,columns=COLS)
    metadata=comp.drop(columns=COLS[0]); metadata.to_json(ROOT/'women-league-meta.json',orient='records',force_ascii=False,indent=2)
    metadata.to_csv(ROOT/'opta_women_league_rankings.csv',index=False)
    groups,gvf=jenks(comp.seasonAverageRating,6)
    tier_by_rating={float(x):6-i for i,g in enumerate(groups) for x in g}
    comp['Sporting tier']=comp.seasonAverageRating.map(tier_by_rating)
    comp.to_csv(ROOT/'wyscout_women_league_mapping.csv',index=False)
    d=pd.read_csv(csv,usecols=['League','Team within selected timeframe'])
    leagues=pd.DataFrame({'Wyscout league (exact)':sorted(d.League.unique())})
    leagues[COLS[0]]=leagues.iloc[:,0].map(lambda x:SEASON.sub('',x))
    tiers=leagues.merge(comp,on=COLS[0],how='left',validate='many_to_one')
    assert tiers.seasonAverageRating.notna().all(),tiers[tiers.seasonAverageRating.isna()]
    tiers['Opta rating']=tiers.seasonAverageRating
    tiers['Competition type']='Senior women’s league'
    tiers['Mapping confidence']='Exact reviewed competition alignment'
    tiers['Tier model']='Jenks natural breaks (6 tiers; 20 competitions)'
    tiers.to_csv(ROOT/'wyscout_women_league_tiers.csv',index=False)
    fit=[]
    for k in range(2,11):
        gs,f=jenks(comp.seasonAverageRating,k)
        fit.append({'tiers':k,'GVF':f,'groups':' | '.join(f'{min(g):.10f}–{max(g):.10f}' for g in reversed(gs))})
    pd.DataFrame(fit).to_csv(ROOT/'women_jenks_model_selection.csv',index=False)
    audit=d.drop_duplicates().rename(columns={'League':'wyscout_league','Team within selected timeframe':'wyscout_team'}).sort_values(['wyscout_league','wyscout_team'])
    audit['match_status']='rating_not_recovered'; audit['opta_team_id']=''; audit['opta_competition_at_snapshot']='';audit['opta_competition_country']='';audit['opta_snapshot_date']='';audit['opta_rating_at_snapshot']=np.nan;audit['competition_relationship']='unverified'
    audit.loc[audit.wyscout_team.str.contains('Bollstanäs|Mallbacken|Sunnanå|Team TG',case=False,na=False),'match_status']='reported_unranked_pending_audit'
    audit.to_csv(ROOT/'wyscout_women_club_audit.csv',index=False)
    pd.DataFrame(columns=['snapshot_date','opta_team_id','competition_country','competition','opta_rating']).to_csv(ROOT/'opta_women_club_rankings.csv',index=False)
    print(f'{len(comp)} competitions; {len(tiers)} seasons; {len(audit)} club-seasons; Jenks 6 GVF {gvf:.6%}')
    print(comp[['Wyscout competition (season removed)','seasonAverageRating','Sporting tier']].sort_values('seasonAverageRating',ascending=False).to_string(index=False))
    print('Tier ranges',[(6-i,float(min(g)),float(max(g))) for i,g in enumerate(groups)])
if __name__=='__main__':
    import sys
    build(sys.argv[1])
