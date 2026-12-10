"""Minimal smoke test for SAA: test import, zone computation, and basic function structure."""
import os
import sys
import numpy as np

# Force CPU for smoke test
os.environ['CLIMX_DEV'] = 'cpu'
os.environ['CLIMX_ROOT'] = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5'
os.environ['CLIMX_DOMAIN'] = 'land'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/src')

def test_import():
    print("Testing SAA module import...")
    
    import saa
    print("SAA module imported successfully")
    
    # Check that main functions exist
    assert hasattr(saa, 'spatially_adaptive_predict')
    assert hasattr(saa, 'run_saa')
    assert hasattr(saa, 'main')
    assert hasattr(saa, 'compute_zones')
    assert hasattr(saa, 'compute_zone_gmt')
    assert hasattr(saa, 'compute_climatology')
    print("All expected functions present")
    
    # Test climatology computation (fast check)
    print("Testing climatology computation...")
    tas_clim = saa.compute_climatology('tas')
    pr_clim = saa.compute_climatology('pr')
    print(f"  tas clim: shape={tas_clim.shape}, range=[{tas_clim.min():.1f}, {tas_clim.max():.1f}]")
    print(f"  pr clim: shape={pr_clim.shape}, range=[{pr_clim.min():.4f}, {pr_clim.max():.4f}]")
    assert tas_clim.shape == (saa.C,)
    assert pr_clim.shape == (saa.C,)
    assert not np.any(np.isnan(tas_clim))
    assert not np.any(np.isnan(pr_clim))
    
    # Test zone computation (uses cache if available, otherwise computes)
    print("Testing zone computation...")
    zone_id, zone_centers = saa.compute_zones()
    print(f"  Zones computed: {len(np.unique(zone_id))} zones, {len(zone_id)} cells")
    print(f"  Zone sizes: {np.bincount(zone_id)}")
    assert len(np.unique(zone_id)) == 8
    assert len(zone_id) == saa.C
    assert not np.any(np.isnan(zone_id))
    
    # Test K_z allocation
    K = 160
    zone_sizes = np.bincount(zone_id, minlength=8)
    total_cells = zone_sizes.sum()
    K_z = np.maximum(20, (K * np.sqrt(zone_sizes / total_cells)).astype(int))
    K_z = np.minimum(K_z, K)
    print(f"  K_z allocation: {K_z}, sum={K_z.sum()}")
    
    print("\nSmoke test PASSED")
    return 0


if __name__ == '__main__':
    sys.exit(test_import())
