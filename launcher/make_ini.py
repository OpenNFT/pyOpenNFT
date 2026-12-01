import argparse
import configparser
from pathlib import Path, PurePosixPath


def read_ini(path):
    ini = configparser.ConfigParser(interpolation=None)
    ini.optionxform = str
    ini.read(path, encoding='utf-8')
    return ini


def basename(value):
    return PurePosixPath(value.replace('\\', '/')).name


def rewrite(ini, data, work, watch, online):
    g = ini['General']
    paths = {
        'WatchFolder': watch,
        'WorkFolder': work,
        'RoiFilesFolder': data / 'rois',
        'MCTempl': data / 'epi_template' / basename(g['MCTempl']),
        'StructBgFile': data / 'structural' / basename(g['StructBgFile']),
        'StimulationProtocol': data / 'protocols' / basename(g['StimulationProtocol']),
    }
    if g.get('WeightsFileName', '').strip():
        paths['WeightsFileName'] = data / 'weights'
    for key, path in paths.items():
        g[key] = path.resolve().as_posix()
    g['OfflineMode'] = 'false' if online else 'true'
    return paths


def main():
    parser = argparse.ArgumentParser(description='rewrite ini paths for this machine')
    parser.add_argument('--src', type=Path, required=True, help='source ini file')
    parser.add_argument('--data', type=Path, required=True, help='fMRI input folder (dicom/, rois/, ...)')
    parser.add_argument('--work', type=Path, required=True, help='folder pyOpenNFT writes its results into')
    parser.add_argument('--watch', type=Path, help='folder the volumes arrive in (online mode)')
    parser.add_argument('--dst', type=Path, required=True, help='where to write the ini file')
    args = parser.parse_args()

    ini = read_ini(args.src)
    online = args.watch is not None
    paths = rewrite(ini, args.data, args.work, args.watch if online else args.data / 'dicom', online)
    for key in ('WatchFolder', 'WorkFolder'):
        paths[key].mkdir(parents=True, exist_ok=True)

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, 'w', encoding='utf-8') as f:
        ini.write(f, space_around_delimiters=False)
    print(f'written {args.dst}')


if __name__ == '__main__':
    main()
