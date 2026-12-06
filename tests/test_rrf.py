from src.main import rrf
def test_rrf_prefers_high_ranked_items():
    result=rrf([[1,2,3],[1,4,5]],k=60)
    assert result[0] == 1
def test_weight_is_respected():
    assert rrf([[1],[2]],weight=1.0)[0] == 1
    assert rrf([[1],[2]],weight=0.0)[0] == 2
