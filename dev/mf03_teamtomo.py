"""mf03: TeamTomo torch-segment-tomogram (easymode membrane network) on the same 10 A slabs, default settings (2 passes, threshold 0.5); deconvolved and raw input. Arg: F"""
import sys, json, time, numpy as np, mrcfile, torch, csv; from torch_segment_tomogram import predict_probabilities
F = sys.argv[1]; SP = json.load(open(F + '/bench/split.json')); R = []; print(torch.cuda.get_device_name()); predict_probabilities(torch.randn(48, 256, 256), 10., 'membrane')
for s in SP:
    for t in SP[s]['test']:
        for a in ('deconv', 'raw'):
            t0 = time.time(); v = torch.tensor(mrcfile.read(f'{F}/bench/slabs/{t}_{a}.mrc').astype(np.float32)); t1 = time.time(); p = predict_probabilities(v, 10., 'membrane').cpu().numpy(); t2 = time.time(); np.savez_compressed(f'{F}/bench/teamtomo/{t}_{a}.npz', p=(p * 255).astype(np.uint8)); R.append((t, f'TeamTomo ({a})', t1 - t0, t2 - t1)); print(t, a, v.shape, f'{t2 - t1:.1f} s, {100 * (p > .5).mean():.2f} % membrane', flush=True)
w = csv.writer(open(F + '/bench/time_teamtomo.csv', 'w')); w.writerow(['tomo', 'method', 'read', 'run']); w.writerows(R); print('peak GPU memory %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9)); print('teamtomo done')
