"""Print the Kaggle accelerator quota of the authenticated account (read-only)."""
from kagglesdk.kernels.types import kernels_api_service as t
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
with api.build_kaggle_client() as k:
    d = k.kernels.kernels_api_client.get_accelerator_quota_statistics(t.ApiGetAcceleratorQuotaStatisticsRequest()).to_dict()
    g = d['gpuQuota']
    used = float(g['timeUsed'].rstrip('s').split('.')[0])
    print('GPU used %.2f h | reserved %s | allowed field %s | refresh %s' % (used / 3600, g.get('timeReserved'), g.get('totalTimeAllowed'), d.get('quotaRefreshTime')))
