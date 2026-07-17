import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_imports():
    from analysis.info_theory import InformationTheory
    from analysis.statistical_tests import StatisticalTests
    from models.ml_trainer import MLTrainerV2
    assert True

def test_entropy():
    from analysis.info_theory import InformationTheory
    import numpy as np
    seq = np.random.randint(0, 10, 1000)
    h = InformationTheory.shannon_entropy(seq)
    assert 3.2 < h < 3.4

def test_runs_test():
    from analysis.statistical_tests import StatisticalTests
    import numpy as np
    seq = np.random.randint(0, 10, 1000)
    z, p = StatisticalTests.runs_test(seq)
    assert p > 0.01
