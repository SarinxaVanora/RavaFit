import os
from thread_budget import prepare_pool,geometry_rows

def test_pool_keeps_user_single_thread_setting(monkeypatch):
    monkeypatch.setenv('NUMBA_NUM_THREADS','1')
    monkeypatch.setattr(os,'cpu_count',lambda:16)
    assert prepare_pool()==1
    assert os.environ['NUMBA_NUM_THREADS']=='1'

def test_pool_raises_only_shared_geometry_cap(monkeypatch):
    monkeypatch.setenv('NUMBA_NUM_THREADS','2')
    monkeypatch.setattr(os,'cpu_count',lambda:16)
    monkeypatch.delenv('RAVAFIT_GEOMETRY_THREADS',raising=False)
    assert prepare_pool()==2
    assert os.environ['NUMBA_NUM_THREADS']=='4'

def test_geometry_rows_restores_active_budget():
    from numba import config,get_num_threads,set_num_threads
    original=get_num_threads()
    if config.NUMBA_NUM_THREADS<2:return
    try:
        set_num_threads(2)
        with geometry_rows():
            assert get_num_threads()==min(4,config.NUMBA_NUM_THREADS)
        assert get_num_threads()==2
    finally:set_num_threads(original)
