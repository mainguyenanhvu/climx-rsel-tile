"""Minimal smoke test for PCWA: just test import and basic function structure."""
import os
import sys

# Force CPU for smoke test
os.environ['CLIMX_DEV'] = 'cpu'
os.environ['CLIMX_ROOT'] = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5'
os.environ['CLIMX_DOMAIN'] = 'land'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/src')

def test_import():
    print("Testing PCWA module import...")
    
    # This should work without heavy computation
    import pcwa
    print("PCWA module imported successfully")
    
    # Check that main functions exist
    assert hasattr(pcwa, 'pattern_correlation_weighted_predict')
    assert hasattr(pcwa, 'run_pcwa')
    assert hasattr(pcwa, 'main')
    print("All expected functions present")
    
    # Test cosine similarity helper
    import numpy as np
    def cos_sim(a, b):
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return np.dot(a, b) / (na * nb)
    
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([2.0, 0.0, 0.0])  # parallel
    assert abs(cos_sim(a, b) - 1.0) < 1e-6
    
    b = np.array([-1.0, 0.0, 0.0])  # anti-parallel
    assert abs(cos_sim(a, b) - (-1.0)) < 1e-6
    
    b = np.array([0.0, 1.0, 0.0])  # orthogonal
    assert abs(cos_sim(a, b)) < 1e-6
    
    print("Cosine similarity helper works correctly")
    
    print("\nSmoke test PASSED")
    return 0


if __name__ == '__main__':
    sys.exit(test_import())
