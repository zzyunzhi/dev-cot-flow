"""Check isomorphism across panels, allowing arbitrary relabeling even of the clue."""
import networkx as nx,json
from collections import defaultdict
buckets=defaultdict(list)
for file in ['graphs.json','fresh.json','additional.json']:
    bank=json.load(open(file))
    rows=bank if file=='additional.json' else [e for key in ['sparse','dense'] for _,n,e in bank[key]]
    for edges in rows:
        g=nx.Graph()
        g.add_nodes_from(range(24))
        g.add_edges_from(edges)
        key=tuple(sorted(d for _,d in g.degree()))
        assert not any(nx.is_isomorphic(g,h) for h in buckets[key])
        buckets[key].append(g)
print(sum(map(len,buckets.values())),'nonisomorphic graphs')
