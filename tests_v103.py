"""Headless core regression: real source functions, no Streamlit UI. Run with both exports and original repository ZIP."""
import ast, sys, types, zipfile, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
from women_workspace import women_lookup, women_tier_reference, dataset_conflicts, WOMEN_META, WOMEN_MAPPING
ROOT=Path(__file__).resolve().parent
class Stub(types.ModuleType):
    def __init__(self,women):
        super().__init__('streamlit'); self.session_state={}; self.sidebar=self; self.women=women
    def radio(self,*a,**kw): return "Women's football" if self.women else "Men's football"
    def cache_data(self,*a,**kw): return lambda fn:fn
    def __getattr__(self,key): return lambda *a,**kw:None

def load_core(source,women=False):
    tree=ast.parse(source); nodes=[]
    for node in tree.body:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and ast.unparse(node.value).startswith('st.sidebar.header("Upload"'):
            break
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='APP_PAGES' for t in node.targets): break
        nodes.append(node)
    sys.modules['streamlit']=Stub(women)
    ns={'__file__':str(ROOT/'football_scout_app.py')}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<core>','exec'),ns)
    return ns

def run(men_path,women_path,original_zip):
    with zipfile.ZipFile(original_zip) as z:
        path=next(n for n in z.namelist() if n.endswith('/football_scout_app.py'))
        original=z.read(path).decode('utf-8-sig')
        for name in ('profiles_config.py','league-meta.json','opta_mens_club_rankings_2026-11-20.csv','wyscout_league_tiers_v8_reference.csv','wyscout_opta_club_audit.csv','team_projection_data.py'):
            member=next(n for n in z.namelist() if n.endswith('/'+name)); assert z.read(member)==(ROOT/name).read_bytes(), name
    print('PASS: six original men-specific/reference and profile files byte-identical',flush=True)
    updated=(ROOT/'football_scout_app.py').read_text()
    base=load_core(original); men=load_core(updated); women=load_core(updated,True)
    assert men['LEAGUE_TRANSLATION_BETA']==base['LEAGUE_TRANSLATION_BETA']==women['LEAGUE_TRANSLATION_BETA']==.02
    assert men['CLUB_TRANSLATION_BETA']==base['CLUB_TRANSLATION_BETA']==.02 and women['CLUB_TRANSLATION_BETA']==0
    assert men['OPTA_LEAGUE_META_PATH']!=women['OPTA_LEAGUE_META_PATH'] and men['AUDIT_PATH']!=women['AUDIT_PATH']
    md=men['preprocess'](men['load_csv'](Path(men_path).read_bytes(),str(men_path)))
    wd=women['preprocess'](women['load_csv'](Path(women_path).read_bytes(),str(women_path)))
    print(f'PASS: parsed/preprocessed {len(md):,} men and {len(wd):,} women rows',flush=True)
    assert not dataset_conflicts(md.League.unique(),False),dataset_conflicts(md.League.unique(),False)
    assert not dataset_conflicts(wd.League.unique(),True),dataset_conflicts(wd.League.unique(),True)
    assert dataset_conflicts(md.League.unique(),True) and dataset_conflicts(wd.League.unique(),False)
    print('PASS: known opposite-workspace exports rejected; correct exports accepted',flush=True)
    ml=tuple(sorted(md.League.unique())); wl=tuple(sorted(wd.League.unique()))
    a=base['build_league_strength_lookup'](ml,str(base['OPTA_LEAGUE_META_PATH'])); b=men['build_league_strength_lookup'](ml,str(men['OPTA_LEAGUE_META_PATH']))
    pd.testing.assert_frame_equal(a,b)
    print(f'PASS: men’s league matches and ratings identical ({len(a)}/{len(ml)})',flush=True)
    w=women['build_league_strength_lookup'](wl,str(women['OPTA_LEAGUE_META_PATH']))
    assert len(w)==len(wl)==38; tiers=women_tier_reference(wl); assert set(tiers['Sporting tier'])==set(range(1,7))
    assert women_lookup(['England Premier League 2026','Unknown Women 2026']).empty
    assert women_lookup(['Canada Northern Super League 2027']).rating.iloc[0]==w.loc[w.League.eq('Canada Northern Super League 2026'),'rating'].iloc[0]
    assert women_lookup(wl,ROOT/'nonexistent.csv').empty
    assert women['load_opta_league_meta'](str(ROOT/'nonexistent'/'women-league-meta.json')).empty
    print('PASS: 38/38 women’s seasons rated, six tiers, known new seasons map, unknowns fail closed',flush=True)
    # Test all roles at the 2026 season, across all rows with 900+ minutes and eligible role families.
    for label,df,core in [('men',md,men),('women',wd,women)]:
        season=df.loc[df['Season group'].eq(2026)&df['Minutes played'].ge(900)]
        valid=0; counts={}; role_scores={}
        for role in core['PROFILES']:
            pool=core['benchmark_population_for_role'](season,role,'Role position',[])
            if pool.empty: continue
            got,_=core['role_score_for_population_depth'](pool,pool,role,'Complete 15',.7)
            x=got['_shadow_role_score']; counts[role]=int(x.notna().sum()); valid+=counts[role]
            if label=='men':
                prior,_=base['role_score_for_population_depth'](pool,pool,role,'Complete 15',.7)
                pd.testing.assert_series_equal(prior['_shadow_role_score'],x,check_exact=True)
            role_scores[role]=x
        assert len(counts)==21 and min(counts.values())>0,counts
        print(f'PASS: {label}: 21 roles, {valid:,} rankable role-player rows; '+('all exact original score matches' if label=='men' else 'independent women’s benchmark'),flush=True)
        if label=='women':
            role='Full-Back'; x=role_scores[role]; pool=season.loc[x.index]; ratings=w.set_index('League').rating
            target='Canada Northern Super League 2026'; ref=ratings[target]; assert tiers.loc[target,'Sporting tier']==4
            team=pool['Team within selected timeframe'].eq('Halifax Tides')&pool.League.eq(target)
            squad=x[team].dropna(); assert len(squad)>0
            cand=x[~team].dropna(); delta=pool.loc[cand.index,'League'].astype(str).map(ratings)-ref
            assert delta.notna().all(); baseline=cand.sort_values(ascending=False).head(20).index
            rows=[]
            for beta in [0,.01,.015,.02,.025,.03]:
                adj=cand+beta*delta; top=adj.sort_values(ascending=False).head(20).index
                rows.append({'beta':beta,'rankable_candidates':len(adj),'top20_overlap_with_unadjusted':len(set(top)&set(baseline)),'max_abs_adjustment':float((beta*delta).abs().max()),'spearman_vs_unadjusted':float(cand.rank().corr(adj.rank()))})
            pd.DataFrame(rows).to_csv(ROOT/'women_coefficient_sensitivity_example.csv',index=False)
            print(f'PASS: Halifax Tides target rating {ref:.10f}, Tier 4, {len(squad)} rankable full-back benchmark players; {len(cand)} other rankable players; sensitivity example exported',flush=True)
    print('All headless regression tests passed. Live Streamlit UI NOT tested.',flush=True)
if __name__=='__main__': run(*sys.argv[1:])
