import os
import shutil
import argparse

def clear_pycache(target_dir: str):
    '''
    Recursively walk the target path and delete every __pycache__ folder.
    
    Parameters:
        target_dir (str): root directory to clean.
    '''
    deleted_count = 0
    target_dir = os.path.abspath(target_dir)

    print(f'Cleaning __pycache__ under {target_dir} ...')
    
    for root, dirs, files in os.walk(target_dir):
        if '__pycache__' in dirs:
            cache_dir = os.path.join(root, '__pycache__')
            try:
                shutil.rmtree(cache_dir)
                print(f'Deleted: {cache_dir}')
                deleted_count += 1
                
                dirs.remove('__pycache__')
            except Exception as e:
                print(f'Error deleting {cache_dir}: {e}')
                
    print(f'Done. Removed {deleted_count} __pycache__ cache directories.')

def main():
    parser = argparse.ArgumentParser(description='Recursively clean every __pycache__ folder under the target path')
    parser.add_argument('target_path', type=str, nargs='?', default='.', 
                        help='root directory to clean (defaults to the current directory)')
    args = parser.parse_args()

    if not os.path.isdir(args.target_path):
        print(f'error: directory does not exist - {args.target_path}')
        return

    clear_pycache(args.target_path)