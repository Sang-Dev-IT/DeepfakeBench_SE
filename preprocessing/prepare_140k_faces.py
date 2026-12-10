"""
Convert the Kaggle "140k Real and Fake Faces" image dataset (xhlulu/140k-real-and-fake-faces)
into the layout and JSON format that DeepfakeBench expects.

Every image is treated as a one-frame "video":

    datasets/rgb/RealFake140k/{real,fake}/frames/{class}_{split}_000001/000000.jpg
    preprocessing/dataset_json/RealFake140k.json

The numeric file stem is required because abstract_dataset.py sorts frame paths with
int(<file stem>).

Usage:
    python preprocessing/prepare_140k_faces.py --src <extracted kaggle folder>
    python preprocessing/prepare_140k_faces.py --src <folder> --train 2000 --val 500 --test 500
"""
import argparse
import json
import os
import random
import shutil

DATASET_NAME = 'RealFake140k'
IMG_EXT = ('.jpg', '.jpeg', '.png')
# Kaggle folder name -> split key used in DeepfakeBench JSON
SPLIT_ALIASES = {'train': 'train', 'valid': 'val', 'val': 'val', 'test': 'test'}


def find_split_dirs(src):
    """Return {split: dir} for every folder named train/valid/test that holds real/ and fake/."""
    found = {}
    for root, dirs, _ in os.walk(src):
        name = os.path.basename(root).lower()
        if name in SPLIT_ALIASES and 'real' in dirs and 'fake' in dirs:
            found[SPLIT_ALIASES[name]] = root
    return found


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True, help='Folder where the Kaggle zip was extracted.')
    p.add_argument('--rgb_dir', default='./datasets/rgb', help='DeepfakeBench rgb_dir.')
    p.add_argument('--json_dir', default='./preprocessing/dataset_json', help='DeepfakeBench dataset_json_folder.')
    p.add_argument('--train', type=int, default=None, help='Max images per class for train (default: all).')
    p.add_argument('--val', type=int, default=None, help='Max images per class for val (default: all).')
    p.add_argument('--test', type=int, default=None, help='Max images per class for test (default: all).')
    p.add_argument('--seed', type=int, default=1024)
    args = p.parse_args()

    split_dirs = find_split_dirs(args.src)
    missing = {'train', 'val', 'test'} - set(split_dirs)
    if missing:
        raise SystemExit(f'Could not find split folder(s) {sorted(missing)} (each with real/ and fake/) under {args.src}')

    limits = {'train': args.train, 'val': args.val, 'test': args.test}
    rng = random.Random(args.seed)
    out_root = os.path.join(args.rgb_dir, DATASET_NAME)
    info = {DATASET_NAME: {}}

    for cls in ('real', 'fake'):
        label = f'{DATASET_NAME}_{cls}'
        info[DATASET_NAME][label] = {}
        for split in ('train', 'val', 'test'):
            src_dir = os.path.join(split_dirs[split], cls)
            files = list_images(src_dir)
            if limits[split] is not None and limits[split] < len(files):
                files = sorted(rng.sample(files, limits[split]))

            entries = {}
            for i, fname in enumerate(files):
                ext = os.path.splitext(fname)[1].lower()
                # video_auc in training/metrics/utils.py groups frames by parent folder name
                # alone, so every image needs its own folder, unique across classes and splits.
                rel_dir = f'{DATASET_NAME}/{cls}/frames/{cls}_{split}_{i:06d}'
                os.makedirs(os.path.join(args.rgb_dir, rel_dir), exist_ok=True)
                new_name = f'000000{ext}'
                shutil.copy2(os.path.join(src_dir, fname), os.path.join(args.rgb_dir, rel_dir, new_name))
                entries[f'{split}_{i:06d}'] = {'label': label, 'frames': [f'{rel_dir}/{new_name}']}
            info[DATASET_NAME][label][split] = entries
            print(f'{cls:>4} {split:>5}: {len(entries)} images')

    os.makedirs(args.json_dir, exist_ok=True)
    json_path = os.path.join(args.json_dir, f'{DATASET_NAME}.json')
    with open(json_path, 'w') as f:
        json.dump(info, f)
    print(f'Wrote {json_path}\nImages under {out_root}')


if __name__ == '__main__':
    main()
