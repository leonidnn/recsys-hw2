from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit

SEED=42


def als(matrix, rank=24, iterations=5, alpha=15., reg=.20):
    """Implicit ALS: c_ui = 1 + alpha * r_ui for nonzero observations."""
    rng=np.random.default_rng(SEED)
    item=rng.normal(0,.1,(matrix.shape[1],rank)).astype(np.float32)
    eye=np.eye(rank,dtype=np.float32)*reg
    def solve(x, factor):
        gram=factor.T@factor+eye
        result=np.zeros((x.shape[0],rank), dtype=np.float32)
        for row in range(x.shape[0]):
            indices=x.indices[x.indptr[row]:x.indptr[row+1]]
            if not len(indices):
                continue
            weights=alpha*x.data[x.indptr[row]:x.indptr[row+1]]
            block=factor[indices]
            lhs=gram+(block.T*weights)@block
            rhs=block.T@(1+weights)
            result[row]=np.linalg.solve(lhs,rhs)
        return result
    transposed=matrix.T.tocsr()
    for _ in range(iterations):
        user=solve(matrix,item)
        item=solve(transposed,user)
    return normalize(item)


def prepare_catalog(history, metadata, max_items=7000):
    positive=Counter(i for ratings in history.values() for i,r in ratings.items() if r==1)
    count=Counter(i for ratings in history.values() for i in ratings)
    items=sorted(positive,key=lambda i:(-positive[i],i))
    items=[i for i in items if i in metadata][:max_items]
    if len(items)<8:
        raise ValueError('catalog too small; verify item ids and text fields')
    return items,positive,count


def history_matrix(history, items):
    index={item:i for i,item in enumerate(items)}
    row,col=[],[]
    for u,ratings in enumerate(history.values()):
        for item,score in ratings.items():
            if score==1 and item in index:
                row.append(u)
                col.append(index[item])
    return csr_matrix((np.ones(len(row),dtype=np.float32),(row,col)),
                      shape=(len(history),len(items)))


PAIR_FEATURES=['als','graph','co_click','jaccard','char_sim','seed_pop','cand_pop','cand_rate','same_token_count']
ATTR_FEATURES=PAIR_FEATURES+['rel','word_sim','text_emb','hybrid']


def build_pairs(history, metadata, items, positive, count, neighbors=70):
    hist=history_matrix(history,items)
    factors=als(hist)
    texts=[metadata[item] for item in items]
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000,dtype=np.float32).fit_transform(texts)
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=2,max_features=45000,dtype=np.float32).fit_transform(texts)
    n_components=min(64, max(1,min(word.shape)-1))
    semantic=normalize(TruncatedSVD(n_components=n_components,random_state=SEED).fit_transform(word))
    co=(hist.T@hist).tocsr()
    # Two-step walk item -> user -> item with RP3beta-style popularity penalty.
    item_user=normalize(hist.T.tocsr(),norm='l1',axis=1)
    user_item=normalize(hist,norm='l1',axis=1)
    graph=(item_user@user_item).tocsr()
    lengths=np.log1p([len(text.split()) for text in texts])
    popularity=np.array([positive[i] for i in items],dtype=float)
    activity=np.array([count[i] for i in items],dtype=float)
    frames=[]
    k=min(neighbors,len(items)-1)
    for start in range(0,len(items),128):
        stop=min(start+128,len(items))
        collaborative=factors[start:stop]@factors.T
        content=semantic[start:stop]@semantic.T
        walk=graph[start:stop].toarray()/np.maximum(popularity,1)**.4
        for row,anchor in enumerate(range(start,stop)):
            collaborative[row,anchor]=-np.inf
            content[row,anchor]=-np.inf
            walk[row,anchor]=0
            graph_score=walk[row]/max(float(walk[row].max()),1e-8)
            sims=collaborative[row]
            embs=content[row]
            coll_set=np.argpartition(-sims,k-1)[:k]
            cont_set=np.argpartition(-embs,k-1)[:k]
            graph_set=np.argpartition(-graph_score,k-1)[:k]
            graph_set=graph_set[graph_score[graph_set]>0]
            candidates=np.unique(np.r_[coll_set,cont_set,graph_set])
            lexical=cosine_similarity(word[anchor],word[candidates]).ravel()
            char_sim=cosine_similarity(char[anchor],char[candidates]).ravel()
            shared=np.asarray(co[anchor,candidates].todense()).ravel()
            denom=popularity[anchor]+popularity[candidates]-shared
            frame=pd.DataFrame({
                'anchor':anchor,'candidate':candidates,
                'als':sims[candidates],'graph':graph_score[candidates],'text_emb':embs[candidates],
                'word_sim':lexical,'char_sim':char_sim,'co_click':np.log1p(shared),
                'jaccard':shared/np.maximum(denom,1),
                'seed_pop':np.log1p(popularity[anchor]),'cand_pop':np.log1p(popularity[candidates]),
                'cand_rate':(popularity[candidates]+1)/(activity[candidates]+2),
                'same_token_count':np.abs(lengths[anchor]-lengths[candidates]),
            })
            frame['hybrid'] = .4*frame['als']+.4*frame['text_emb']+.2*frame['graph']
            frames.append(frame)
    return pd.concat(frames,ignore_index=True)


def fit_relevance(pairs, seed=SEED):
    key=np.minimum(pairs.anchor,pairs.candidate).astype('int64')*(int(pairs[['anchor','candidate']].max().max())+1)+np.maximum(pairs.anchor,pairs.candidate)
    fit,valid=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(pairs,groups=key))
    # Lexical tf-idf and dense lsa as a weak teacher. Neither score is fed to the relevance classifier.
    teacher=.5*pairs.word_sim+.5*pairs.text_emb
    cutoff=teacher.iloc[fit].quantile(.60)
    pairs=pairs.copy()
    pairs['label']=(teacher>=cutoff).astype('int8')
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,random_state=seed)
    model.fit(pairs.iloc[fit][PAIR_FEATURES],pairs.iloc[fit].label)
    pairs['rel']=model.predict_proba(pairs[PAIR_FEATURES])[:,1]
    threshold=float(pairs.iloc[fit].rel.quantile(.35))
    pairs['keep']=pairs.rel>=threshold
    pairs['heldout']=False
    pairs.loc[valid,'heldout']=True
    return pairs, {'teacher_cutoff':float(cutoff),'threshold':threshold,'training_pairs':len(fit),'heldout_pairs':len(valid)}


def by_anchor(pairs):
    return {int(anchor):group.copy() for anchor,group in pairs.groupby('anchor',sort=False)}


def examples(history, target, grouped, index, max_anchors=30):
    chunks=[]
    for user,ratings in target.items():
        available={index[i]:r for i,r in ratings.items() if i in index}
        anchors=[index[i] for i,r in history[user].items() if r==1 and i in index]
        for anchor in anchors[:max_anchors]:
            # No unlabeled items: only known rating 0 or 1.
            candidates=grouped[anchor]
            group=candidates[candidates.keep & candidates.candidate.isin(available)].copy()
            if group.empty:
                continue
            group['user']=user
            group['target']=group.candidate.map(available).astype('int8')
            chunks.append(group)
    if not chunks:
        return pd.DataFrame(columns=['user','anchor','candidate','target']+ATTR_FEATURES)
    return pd.concat(chunks,ignore_index=True)


def fit_attraction(pairs, train):
    if len(train)==0 or train.target.nunique()<2:
        raise ValueError('attractiveness needs observed positives and negatives in generated lists')
    model=HistGradientBoostingClassifier(max_iter=120,learning_rate=.07,max_leaf_nodes=15,
                                        min_samples_leaf=30, l2_regularization=1.,random_state=SEED)
    model.fit(train[ATTR_FEATURES],train.target)
    pairs=pairs.copy()
    pairs['attr']=model.predict_proba(pairs[ATTR_FEATURES])[:,1]
    return pairs, model
