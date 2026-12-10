"""GraphML export: one undirected edge per connected pair of patients, weight = cosine similarity.
The .adj.npz files keep the matrix the GCN uses (symmetric edges, self-loops, rows normalized),
in which the two directions of an edge have different weights."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

nx = pytest.importorskip("networkx")
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from src import graph_constructor as gc  # noqa: E402


@pytest.fixture()
def views(tmp_path):
    rng = np.random.default_rng(3)
    tr = pd.DataFrame(rng.random((14, 8)), index=[f"TR{i}" for i in range(14)])
    te = pd.DataFrame(rng.random((5, 8)), index=[f"TE{i}" for i in range(5)])
    params = gc.MOGONETGraphParams(edges_per_node=3)
    gc._write_view_graphs(tr, te, "mrna", tmp_path, params, True, "test")
    return tr, te, params, tmp_path


def test_adjacency_files_are_unchanged(views):
    tr, te, params, out = views
    A = sp.load_npz(out / "mrna_train.adj.npz").toarray()
    assert np.allclose(A.sum(axis=1), 1.0) and np.all(np.diag(A) > 0)          # self-loops, rows sum to 1
    assert not np.allclose(A, A.T)                                             # a weight per direction
    radius = gc.compute_adaptive_radius_parameter_mogonet(tr, params)
    assert np.allclose(A, gc.build_train_adjacency_mogonet(tr, radius=radius, params=params).toarray())


def test_train_graphml_holds_cosine_similarities(views):
    tr, te, params, out = views
    G = nx.read_graphml(out / "mrna_train.graphml")
    assert set(G.nodes) == set(tr.index) and nx.number_of_selfloops(G) == 0
    sim = pd.DataFrame(cosine_similarity(tr), index=tr.index, columns=tr.index)
    assert G.number_of_edges() > 0
    for u, v, d in G.edges(data=True):
        assert d["weight"] == pytest.approx(sim.loc[u, v])
    # the same pairs of patients as in the adjacency the model uses
    A = sp.load_npz(out / "mrna_train.adj.npz").tocoo()
    pairs = {frozenset((tr.index[i], tr.index[j])) for i, j in zip(A.row, A.col) if i != j}
    assert {frozenset(e) for e in G.edges} == pairs
    radius = gc.compute_adaptive_radius_parameter_mogonet(tr, params)
    assert G.graph["edge_weight"] == "cosine similarity"
    assert float(G.graph["cosine_distance_cutoff"]) == pytest.approx(radius)
    assert all(1 - d["weight"] <= radius + 1e-12 for _, _, d in G.edges(data=True))


def test_block_graphml_links_test_patients_to_training_patients_only(views):
    tr, te, params, out = views
    G = nx.read_graphml(out / "mrna_trte_block.graphml")
    assert set(G.nodes) == set(tr.index) | set(te.index) and nx.number_of_selfloops(G) == 0
    both = pd.concat([tr, te])
    sim = pd.DataFrame(cosine_similarity(both), index=both.index, columns=both.index)
    assert G.number_of_edges() > 0
    for u, v, d in G.edges(data=True):
        assert {u[:2], v[:2]} == {"TR", "TE"}                                  # no train-train, no test-test
        assert d["weight"] == pytest.approx(sim.loc[u, v])


def test_similarity_builders_do_not_change_the_default_parameters():
    params = gc.MOGONETGraphParams(edges_per_node=3)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((10, 5)))
    radius = gc.compute_adaptive_radius_parameter_mogonet(X, params)
    S = gc.build_train_similarity_mogonet(X, radius=radius, params=params).toarray()
    assert np.allclose(S, S.T) and np.allclose(np.diag(S), 0)
    assert params.include_self_loops and params.row_normalize
