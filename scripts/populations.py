"""Summarize input distributions at the solver resolution, with all sections included."""
from paired_analysis import D, ROOT, np
import json
from scipy.stats import wasserstein_distance
from compare_policies import ARMS


def summarize():
    from image_store import image_bytes
    from dmegan_examples.registered import encode
    from verify_matched import read
    from io import BytesIO
    from PIL import Image
    raw = []
    for row in read(ROOT/'data/image_index.csv'):
        if row['group']=='dmegan':
            with Image.open(BytesIO(image_bytes(ROOT,row))) as f:
                raw.append(encode(np.asarray(f)))
    historical = []
    for path in sorted((ROOT/'data/agent').glob('section_fields_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            historical.append(z['fields'])
    groups={'historical':np.concatenate(historical),'holdout':np.stack(raw)/255.}
    for key in ['development','calibration','prospective']+['draws_'+a for a in ARMS]:
        parts=[]
        for path in sorted(D.glob(key+'*.npz')):
            with np.load(path,allow_pickle=False) as z:
                parts.append(z['fields'])
        groups[key]=np.concatenate(parts)/255.
    ref=groups['holdout'].mean(axis=(-2,-1)).ravel()
    result={}
    for label,fields in groups.items():
        means=fields.mean(axis=(-2,-1)).ravel()
        result[label]=dict(sections=len(means),mean=float(means.mean()),sd=float(means.std()),
                           mean_within_section_sd=float(fields.std(axis=(-2,-1)).mean()),
                           intensity_W1_to_holdout=float(wasserstein_distance(ref,means)))
    return result


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2))
