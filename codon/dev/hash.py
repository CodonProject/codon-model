import hashlib
import os
import argparse
from typing import Dict

from tqdm import tqdm

def calculate_md5(file_path: str, chunk_size: int = 8192) -> str:
    '''
    Compute the MD5 digest of a single file, with a self-destructing progress bar.
    '''
    md5_hash = hashlib.md5()
    try:
        total_size = os.path.getsize(file_path)
        with tqdm(total=total_size, unit='B', unit_scale=True, unit_divisor=1024, 
                  desc=f'Hashing {os.path.basename(file_path)}', leave=False) as pbar:
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(chunk_size), b''):
                    md5_hash.update(chunk)
                    pbar.update(len(chunk))
                    
        return md5_hash.hexdigest()
    except Exception as e:
        return f'Error: {e}'

def hash_target(target_path: str) -> Dict[str, str]:
    results = {}
    if os.path.isfile(target_path):
        results[target_path] = calculate_md5(target_path)
    elif os.path.isdir(target_path):
        for root, _, files in os.walk(target_path):
            for file in files:
                file_path = os.path.join(root, file)
                results[file_path] = calculate_md5(file_path)
    else:
        raise ValueError(f'invalid path: {target_path}')
    
    return results

def main():
    parser = argparse.ArgumentParser(description='compute the MD5 of a file or of every file in a directory')
    parser.add_argument('target', type=str, help='path of the file or folder whose MD5 should be computed')
    args = parser.parse_args()

    try:
        results = hash_target(args.target)
        for path, md5_val in results.items():
            path = path.replace('\\', '/')
            print(f'{md5_val} ➜ {path}')
    except ValueError as e:
        print(e)

if __name__ == '__main__':
    main()