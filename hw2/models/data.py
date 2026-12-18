import ast
import csv
import gzip
import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 42


def records(path, kind):
    """The course archive uses gzip-compressed CSV with dictionary-valued cells."""
    with gzip.open(path, 'rt', encoding='utf-8-sig') as file:
        first = file.readline()
        if not first:
            raise ValueError(f'empty file: {path}')
        columns=next(csv.reader([first]))
        expected='userId' if kind=='ratings' else 'itemId'
        if expected in columns:
            csv.field_size_limit(2**30)
            from itertools import chain
            for row in csv.DictReader(chain([first],file)):
                key=str(row[expected])
                if kind=='ratings':
                    for field in ('trainRatings','testRatings'):
                        raw=row.get(field) or '{}'
                        try:
                            row[field]=json.loads(raw.replace("'", '"'))
                        except json.JSONDecodeError:
                            row[field]=ast.literal_eval(raw)
                else:
                    row={k:v for k,v in row.items() if k in ('title','content','text','description')}
                yield key,row
            return
        if first.lstrip().startswith('['):
            import ijson
            with gzip.open(path, 'rb') as binary:
                for index, value in enumerate(ijson.items(binary, 'item')):
                    yield str(index), value
            return
        from itertools import chain
        for index, line in enumerate(chain([first], file)):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                key = str(index)
            except json.JSONDecodeError:
                key, raw = line.rstrip('\n').split('\t', 1)
                value = json.loads(raw)
            if isinstance(value, dict):
                key = next((str(value[k]) for k in ('userId', 'itemId', 'id', 'user_id', 'item_id', 'docId') if k in value), key)
                if kind == 'ratings' and 'trainRatings' not in value:
                    for nested_key, nested in value.items():
                        if isinstance(nested, dict) and 'trainRatings' in nested:
                            yield str(nested_key), nested
                    continue
                if kind == 'meta' and key == str(index) and not any(k in value for k in ('title','text','body','description','snippet','content','name')):
                    if value and all(isinstance(v, dict) for v in value.values()):
                        yield from ((str(k),v) for k,v in value.items())
                        continue
            yield key, value


def interactions(ratings):
    rows = []
    for item, value in ratings.items():
        timestamp = None
        if isinstance(value, dict):
            timestamp = next((value[k] for k in ('timestamp','time','ts','date') if k in value), None)
            value = next((value[k] for k in ('rating','value','label','target','score') if k in value), None)
        elif isinstance(value, (tuple,list)):
            if not value:
                continue
            value, *extra = value
            timestamp = extra[0] if extra else None
        try:
            label = float(value)
        except (ValueError,TypeError):
            continue
        rows.append((str(item),label,timestamp))
    return rows


def hashed(value):
    return int.from_bytes(hashlib.blake2b(f'{SEED}:{value}'.encode(),digest_size=8).digest(), 'big')


def load_ratings(path, max_users=6000):
    before = {'users':0,'train_interactions':0,'test_interactions':0}
    train_items, test_items = set(), set()
    heap = []
    for user, data in records(path,'ratings'):
        train = data['trainRatings']
        test = data.get('testRatings', {})
        before['users'] += 1
        before['train_interactions'] += len(train)
        before['test_interactions'] += len(test)
        train_items.update(map(str,train))
        test_items.update(map(str,test))
        # Sample only users with enough known train observations.
        eligible = interactions(train)
        if sum(r == 1 for _,r,_ in eligible) < 2 or sum(r in (0,1) for _,r,_ in eligible) < 6:
            continue
        key = -hashed(user)
        entry = (key,user,eligible,test)
        if len(heap) < max_users:
            heapq.heappush(heap,entry)
        elif key > heap[0][0]:
            heapq.heapreplace(heap,entry)
    before['train_items'] = len(train_items)
    before['test_items'] = len(test_items)
    before['items'] = len(train_items | test_items)
    if not heap:
        raise ValueError('no eligible users; check the structure and labels')
    users = {u:(train,test) for _,u,train,test in sorted(heap,key=lambda x:x[1])}
    return users,before


def split_data(users):
    history, attraction, validation, test = {}, {}, {}, {}
    chronological = 0
    known = {}
    raw_labels = Counter()
    raw_train_popularity = Counter()
    raw_lengths = []
    for user,(ratings,original_test) in users.items():
        raw_labels.update(r for _,r,_ in ratings)
        raw_train_popularity.update(i for i,_,_ in ratings)
        rows = [r for r in ratings if r[1] in (0,1)]
        raw_lengths.append(len(rows))
        # Preserve event order when every interaction has a usable timestamp.
        if all(r[2] is not None for r in rows):
            try:
                rows.sort(key=lambda r: float(r[2]))
            except (TypeError,ValueError):
                rows.sort(key=lambda r: str(r[2]))
            chronological += 1
        else:
            rng = np.random.default_rng(hashed(user))
            rows = [rows[i] for i in rng.permutation(len(rows))]
        n=len(rows)
        h=max(2,int(n*.60))
        mid=min(n-1,h+max(1,int(n*.20)))
        history[user] = {i:int(r) for i,r,_ in rows[:h]}
        attraction[user] = {i:int(r) for i,r,_ in rows[h:mid]}
        validation[user] = {i:int(r) for i,r,_ in rows[mid:]}
        known[user] = {i for i,_,_ in ratings}
        test[user] = original_test
    return history, attraction, validation, test, known, {
        'chronological_users':chronological,'raw_labels':raw_labels,
        'raw_lengths':raw_lengths,'raw_popularity':raw_train_popularity
    }


def text_fields(value):
    if isinstance(value,str):
        return value
    if isinstance(value,list):
        return ' '.join(text_fields(v) for v in value)
    if isinstance(value,dict):
        fields = [v for k,v in value.items() if k.lower() not in {'id','itemid','item_id','userid','url','link','image','timestamp','time','published','created','publisherid'}]
        return ' '.join(text_fields(v) for v in fields)
    return ''


def load_meta(path, catalog):
    result = {}
    for key, value in records(path,'meta'):
        if key in catalog:
            text = ' '.join(text_fields(value).split())
            if text:
                result[key] = text[:4000]
    return result


def locate(folder, name):
    matches = list(Path(folder).rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f'expected exactly one {name} under {folder}; got {len(matches)}')
    return matches[0]
