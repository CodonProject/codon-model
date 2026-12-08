import argparse
import os

from codon.dev.hash import hash_target
from codon.dev.clear import clear_pycache

def handle_hash(args):
    '''Handle the codon hash command'''
    try:
        results = hash_target(args.filename_or_dirname)
        for path, md5_val in results.items():
            print(f'{md5_val}  {path}')
    except ValueError as e:
        print(e)
    except Exception as e:
        print(f'unexpected error: {e}')

def handle_clear(args):
    '''Handle the codon clear command'''
    if not os.path.isdir(args.target_path):
        print(f'error: directory does not exist - {args.target_path}')
        return
    clear_pycache(args.target_path)

def main():
    parser = argparse.ArgumentParser(
        prog='codon',
        description='Codon Model unified command-line toolbox'
    )
    
    subparsers = parser.add_subparsers(title='available subcommands', dest='command', required=True)

    # codon hash
    parser_hash = subparsers.add_parser('hash', help='compute the MD5 of a file or directory')
    parser_hash.add_argument('filename_or_dirname', type=str, help='path of the file or folder whose MD5 should be computed')
    parser_hash.set_defaults(func=handle_hash)

    # codon clear
    parser_clear = subparsers.add_parser('clear', help='recursively clean every __pycache__ cache under a directory')
    parser_clear.add_argument('target_path', type=str, nargs='?', default='.', 
                               help='root directory to clean (defaults to the current directory)')
    parser_clear.set_defaults(func=handle_clear)

    args = parser.parse_args()
    args.func(args)

if __name__ == '__main__':
    main()