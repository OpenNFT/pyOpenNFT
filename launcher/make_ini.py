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


def rewrite(ini, data, out_dir, online):
    g = ini['General']
    run = f"NF_Run_{g.get('NFRunNr', '1')}"
    paths = {
        'WatchFolder': out_dir / 'watch' / run if online else data / 'dicom',
        'WorkFolder': out_dir / data.name,
        'RoiFilesFolder': data / 'rois',
        'MCTempl': data / 'epi_template' / basename(g['MCTempl']),
        'StructBgFile': data / 'structural' / basename(g['StructBgFile']),
        'StimulationProtocol': data / 'protocols' / basename(g['StimulationProtocol']),
    }
    for key, path in paths.items():
        g[key] = path.resolve().as_posix()
    g['OfflineMode'] = 'false' if online else 'true'
    return paths


def main():
    parser = argparse.ArgumentParser(description='rewrite ini paths for this machine')
    parser.add_argument('--src', type=Path, required=True, help='source ini file')
    parser.add_argument('--data', type=Path, required=True, help='data folder (dicom/, rois/, ...)')
    parser.add_argument('--out-dir', type=Path, required=True, help='where to put WorkFolder and the watch folder')
    parser.add_argument('--dst', type=Path, required=True, help='where to write the ini file')
    parser.add_argument('--online', action='store_true', help='watch folder mode')
    args = parser.parse_args()

    ini = read_ini(args.src)
    paths = rewrite(ini, args.data, args.out_dir, args.online)
    for key in ('WatchFolder', 'WorkFolder'):
        paths[key].mkdir(parents=True, exist_ok=True)

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, 'w', encoding='utf-8') as f:
        ini.write(f, space_around_delimiters=False)
    print(f'written {args.dst}')


if __name__ == '__main__':
    main()
