import numpy as np
import pandas as pd


def ndcg(order, positives, k=10):
    gain=sum(1/np.log2(j+2) for j,item in enumerate(order[:k]) if item in positives)
    ideal=sum(1/np.log2(j+2) for j in range(min(k,len(positives))))
    return gain/ideal if ideal else 0.


def recall(order, positives, k):
    return len(set(order[:k])&positives)/len(positives) if positives else 0.


def grouped_ndcg(groups, pairs):
    if groups.empty:
        raise ValueError('no labeled validation candidates')
    scores=pairs.set_index(['anchor','candidate']).attr
    groups=groups.copy()
    groups['attr'] = [scores.loc[a,c] for a,c in zip(groups.anchor,groups.candidate)]
    rows=[]
    for _,g in groups.groupby(['user','anchor']):
        positives=set(g.loc[g.target==1,'candidate'])
        if not positives:
            continue
        row={}
        for score in ['rel','attr']:
            order=g.sort_values([score,'candidate'],ascending=[False,True]).candidate.tolist()
            row[score]=ndcg(order,positives)
        rows.append(row)
    if not rows:
        raise ValueError('no positive labels in validation groups')
    return pd.DataFrame(rows).mean().rename('NDCG@10'), {
        'all_groups':groups.groupby(['user','anchor']).ngroups,
        'groups_with_positive':len(rows),'observations':len(groups)}


def evaluate_eligible(history, known, test, index, decode):
    users={}
    counts={'users_before':len(test),'positive_before':0,'outside_catalog':0,
            'known_targets':0,'excluded_users_no_anchor':0,'excluded_targets_no_anchor':0,
            'excluded_users_no_target':0}
    catalog=set(index)
    for user,ratings in test.items():
        true={i for i,r,_ in decode(ratings) if r==1}
        counts['positive_before']+=len(true)
        counts['outside_catalog']+=len(true-catalog)
        # First exclude targets not in catalog, then known items.
        available=true&catalog
        counts['known_targets']+=len(available&known[user])
        truth={index[i] for i in available-known[user]}
        anchors=[index[i] for i,r in history[user].items() if r==1 and i in index]
        if not anchors:
            counts['excluded_users_no_anchor']+=1
            counts['excluded_targets_no_anchor']+=len(truth)
            continue
        if not truth:
            counts['excluded_users_no_target']+=1
            continue
        users[user]=(anchors,{index[i] for i in known[user] if i in index},truth)
    counts['users_after']=len(users)
    counts['positive_after']=sum(len(u[-1]) for u in users.values())
    return users,counts


def candidate_scores(grouped, anchors, seen, M, filtered):
    scores={}
    for anchor in anchors:
        part=grouped[anchor]
        part=part[part.keep] if filtered else part
        for row in part.itertuples(index=False):
            if row.candidate in seen:
                continue
            old=scores.get(row.candidate,(-np.inf,-np.inf,-np.inf))
            scores[row.candidate]=(max(old[0],row.hybrid),max(old[1],row.rel),max(old[2],row.attr))
    candidates=sorted(scores,key=lambda item:(-scores[item][0],item))[:M]
    return candidates,scores


def final_eval(users, grouped, popularity, M=300):
    rows,recalls=[],[]
    example=None
    for user,(anchors,seen,truth) in users.items():
        before,_=candidate_scores(grouped,anchors,seen,M,False)
        after,scores=candidate_scores(grouped,anchors,seen,M,True)
        recalls.append([recall(before,truth,M),recall(after,truth,M),len(before),len(after)])
        rankings={'popularity':[i for i in popularity if i not in seen][:10]}
        for label,j in [('i2i relevance',1),('i2i attraction',2)]:
            rankings[label]=sorted(after,key=lambda i:(-scores[i][j],i))[:10]
        for label,order in rankings.items():
            rows.append((label,ndcg(order,truth),recall(order,truth,10)))
        if example is None and rankings['i2i relevance']!=rankings['i2i attraction']:
            example=pd.DataFrame({name:pd.Series(order,dtype='Int64') for name,order in rankings.items()})
    if not rows:
        raise ValueError('no eligible test users')
    metrics=pd.DataFrame(rows,columns=['method','NDCG@10','Recall@10']).groupby('method').mean()
    coverage=pd.DataFrame(recalls,columns=['before','after','length_before','length_after']).mean()
    return metrics, coverage, example
