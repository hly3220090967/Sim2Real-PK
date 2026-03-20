import os
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, default=None)
    
    args = parser.parse_args()
    if os.path.exists(args.path):
        if os.path.isdir(args.path):
            for root, dirs, files in os.walk(args.path, topdown=False):
                for name in files:
                    os.remove(os.path.join(root, name))
                for name in dirs:
                    os.rmdir(os.path.join(root, name))
            os.rmdir(args.path)
        elif os.path.isfile(args.path):
            os.remove(args.path)