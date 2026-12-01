import argparse
import configparser
import shutil
import time
from pathlib import Path


def read_ini(path):
    ini = configparser.ConfigParser(interpolation=None)
    ini.optionxform = str
    ini.read(path, encoding='utf-8')
    return ini['General']


def main():
    parser = argparse.ArgumentParser(description='copy DICOM files into the watch folder one per TR')
    parser.add_argument('--ini', type=Path, required=True)
    parser.add_argument('--src', type=Path, required=True, help='folder with *.dcm files')
    parser.add_argument('--clean', action='store_true', help='remove old *.dcm from the watch folder first')
    parser.add_argument('--tr', type=float, help='TR in ms, default is taken from the ini file')
    parser.add_argument('--log', type=Path, help='delivery log')
    args = parser.parse_args()

    ini = read_ini(args.ini)
    tr = (args.tr or float(ini['TR'])) / 1000
    watch = Path(ini['WatchFolder'])
    n_vol = int(ini['NrOfVolumes'])
    files = sorted(args.src.glob('*.dcm'))[:n_vol]
    if not files:
        raise SystemExit(f'no *.dcm files found in {args.src}')

    watch.mkdir(parents=True, exist_ok=True)
    left = sorted(watch.glob('*.dcm'))
    if left:
        if not args.clean:
            raise SystemExit(f'{watch} already contains {len(left)} *.dcm files, use --clean to remove them')
        for f in left:
            f.unlink()
    staging = watch.parent / f'.{watch.name}_staging'
    staging.mkdir(exist_ok=True)

    log_path = args.log or watch.parent / 'scanner_sim_log.csv'
    print(f'{len(files)} volumes -> {watch}, TR {tr * 1000:g} ms')
    with open(log_path, 'w', encoding='utf-8') as log:
        log.write('volume,file,time\n')
        t0 = time.time()
        for k, src in enumerate(files, start=1):
            delay = t0 + (k - 1) * tr - time.time()
            if delay > 0:
                time.sleep(delay)
            tmp = staging / src.name
            shutil.copyfile(src, tmp)
            tmp.replace(watch / src.name)
            stamp = time.time()
            log.write(f'{k},{src.name},{stamp:.6f}\n')
            log.flush()
            print(f'{k:4d}/{len(files)} {src.name}', flush=True)
    staging.rmdir()
    print('done')


if __name__ == '__main__':
    main()
