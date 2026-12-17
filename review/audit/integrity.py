"""Audit raw data independently of scores, including historical artifact checks."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

from .panel import TASKS, OUT, BENCH, DUAL, make_env, save
from physical_model.benchmarks.moments import describe
from physical_model.benchmarks.evaluate import action_stats, evaluation_rows


def key(arr):
    return hashlib.sha256(arr.tobytes()).digest()


def two_room(root):
    with h5py.File(root/TASKS['tworoom']) as f:
        rows,ep,_ = evaluation_rows(f)
        stats = action_stats(f)
        d = torch.load(root/'tworoom-moments.pt',weights_only=True)
        clips = d['row'].numpy()
        assert np.array_equal(ep[clips],d['episode'].numpy())
        assert np.array_equal(ep[clips],ep[clips+50])
        raw = np.stack([f['action'][i:i+50] for i in clips])
        np.testing.assert_array_equal(((raw-stats[0])/stats[1]).reshape(-1,10,10),d['action'].numpy())
        return dict(overlap=len(set(ep[rows])&set(ep[clips])),unique_eval=len(set(ep[rows])),
                    unique_cached=len(set(ep[clips])),all_actions=len(ep),full_stats=[z.tolist() for z in stats])


def inspect(root):
    panel = json.loads((OUT/'panel.json').read_text())
    cache = torch.load(root/'pusht-moments.pt',weights_only=True)
    clips = cache['row'].numpy()
    for seed in [11,23,47]:
        ckpt = torch.load(DUAL/str(seed)/'advisor.pt',weights_only=True)
        assert torch.equal(ckpt['train_ids'],cache['episode'][:500])
        ckpt = torch.load(BENCH/'differentiation'/'results'/str(seed)/'models.pt',weights_only=True)
        assert torch.equal(ckpt['train_ids'],cache['episode'][:500])
        assert torch.equal(ckpt['valid_ids'],cache['episode'][500:600])
    result = {'tworoom':two_room(root)}
    with h5py.File(root/TASKS['pusht']) as f:
        a,s = f['action'][:],f['state'][:]
        ep = f['episode_idx'][:].ravel()
        starts = np.flatnonzero(f['step_idx'][:].ravel()==0)
        ends = np.r_[starts[1:],len(ep)]
        ranges = {ep[x]:(x,y) for x,y in zip(starts,ends)}
        prior = [v for k,vals in panel['groups'].items() if not k.startswith('new') for v in vals]
        new = [t['episode'] for t in panel['tasks']]
        for label,x in [('full_actions',a),('full_states',s),('first_pose',s[:,:5])]:
            def finger(e):
                lo,hi = ranges[e]
                return key(x[lo:lo+1] if label=='first_pose' else x[lo:hi])
            past = set(map(finger,prior))
            now = list(map(finger,new))
            result[label] = dict(previous=sum(v in past for v in now),within_new=len(now)-len(set(now)))
        training = clips[:500,None]+np.arange(51)
        poses = s[training.ravel(),:5].astype('d')
        train_images = set()
        misses = []
        for j,r in enumerate(clips):
            imgs = f['pixels'][r:r+51:5]
            torch.testing.assert_close(describe('pusht',imgs,misses),cache['emb'][j],atol=0,rtol=0)
            if j<500:
                train_images.update(map(key,imgs))
        result.update(checked_cache_frames=len(clips)*11,missing_cache=len(misses))
        queries = []
        pixel_diff, shift, nearest = [],[],[]
        repeated_pose, repeated_img, same_crop = 0,0,0
        for i,t in enumerate(panel['tasks']):
            r = t['row']
            j = r+t['lag']
            start,goal = s[r],s[j]
            env = make_env('pusht',start,goal,42+i)
            actual = env._get_obs()
            at_goal = bool(env.eval_state(goal,actual)[0])
            image = f['pixels'][r]
            drawn = env.render()
            pixel_diff.append(float(np.mean(np.abs(drawn.astype('f')-image))))
            shift.append(float(np.linalg.norm(actual[:2]-start[:2])))
            for img,pose in [(image,start),(f['pixels'][j],goal)]:
                repeated_img += int(key(img) in train_images)
                d = np.abs(poses-pose[:5])
                phi = np.minimum(d[:,4],2*np.pi-d[:,4])
                dist = np.linalg.norm(d[:,:4],axis=1)
                repeated_pose += int(np.any((dist==0)&(phi==0)))
                same_crop += int(np.any((dist<20)&(phi<np.pi/9)))
                nearest.append(float(np.min(np.hypot(dist,phi*(180/np.pi)))))
            # Expert replay is diagnostic only. It cannot affect the policy.
            ok = False
            for action in a[r:j]:
                _,_,done,_,_ = env.step(action)
                ok |= bool(done)
            env.close()
            queries.append(dict(i=i,at_goal=at_goal,expert=ok))
        def stats(values):
            return dict(mean=float(np.mean(values)),median=float(np.median(values)),max=float(np.max(values)),
                        nonzero=int(np.count_nonzero(values)))
        result.update(pose_matches=repeated_pose,rgb_matches=repeated_img,within_threshold=same_crop,
                      nearest_joint_pixel_degrees=stats(nearest),initial_mae=stats(pixel_diff),pusher_shift=stats(shift))
        for label,qs in [('main',queries[:200]),('long',queries[200:])]:
            result[label] = {k:sum(q[k] for q in qs) for k in ('at_goal','expert')}
        # Detect incorrect alignment by a one-step state check vs a shifted action.
        errors = []
        for i,r in enumerate(clips[:500]):
            distances = []
            for k in (0,1):
                env = make_env('pusht',s[r],s[r+1],i+42)
                obs,*_ = env.step(a[r+k])
                distances.append(float(np.linalg.norm(obs['state'][:2]-s[r+1,:2])))
                env.close()
            errors.append(distances)
        result['median_next_pusher_error_current_vs_next_action'] = np.median(errors,axis=0).tolist()
    save(OUT/'integrity.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    inspect(Path(sys.argv[1]))
