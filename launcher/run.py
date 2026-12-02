import signal, socket, subprocess, os, argparse, shutil, sys, threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pylsl
from omegaconf import OmegaConf

import make_ini

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
PY = sys.executable

# required subfolders of <data>/fmri
FMRI_SUBDIRS = ('dicom', 'rois', 'protocols', 'structural', 'epi_template')


def log(msg):
    print(f'[run] {msg}', flush=True)


def resolve(path, base=HERE):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


class Children:
    def __init__(self):
        self.procs = []

    def start(self, name, cmd, cwd, on_line=None, extra_env=None):
        log(f'starting {name}')
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        if extra_env:
            env.update(extra_env)
        kwargs = dict(cwd=cwd, env=env)
        if os.name == 'nt':
            kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs['start_new_session'] = True
        if on_line:
            kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                          errors='replace')
        proc = subprocess.Popen([str(c) for c in cmd], **kwargs)
        if on_line:
            threading.Thread(target=self._pump, args=(proc, on_line), daemon=True).start()
        self.procs.append((name, proc))
        return proc

    @staticmethod
    def _pump(proc, on_line):
        for line in proc.stdout:
            sys.stdout.write(line)
            on_line(line)

    def _stop_posix(self, name, proc):
        # SIGTERM first, so that pyOpenNFT can save its prediction log, then kill the rest of the group
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                log(f'{name}: did not exit after SIGTERM, killing')
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            log(f'{name}: still running after SIGKILL (pid {proc.pid})')

    def stop_all(self):
        for name, proc in reversed(self.procs):
            log(f'stopping {name}')
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
            else:
                self._stop_posix(name, proc)


def stream_exists(name, timeout=1):
    return bool(pylsl.resolve_byprop('name', name, timeout=timeout))


def prediction_ready(host, port):
    try:
        with urllib.request.urlopen(f'http://{host}:{port}/get_prediction', timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


def wait_for(predicate, timeout, what, procs=()):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if predicate():
            log(f'{what}: ready ({time.time() - t0:.0f} s)')
            return
        for name, proc in procs:
            if proc.poll() is not None:
                raise SystemExit(f'{name} exited unexpectedly (code {proc.returncode})')
        time.sleep(1)
    raise SystemExit(f'timed out waiting for: {what} ({timeout} s)')


def check_nothing_running(stream, host, port, with_server):
    if with_server:
        with socket.socket() as s:
            s.settimeout(2)
            if s.connect_ex((host, port)) == 0:
                raise SystemExit(f'port {port} is busy: the prediction server is already running')
    for name in ('EEG_raw', stream):
        if stream_exists(name):
            raise SystemExit(f'LSL stream {name} already exists: NFB is already running')


def find_protocol(data, name):
    folder = data / 'fmri' / 'protocols'
    if name:
        path = resolve(name, data)
        return folder / name if not path.exists() and (folder / name).exists() else path
    found = sorted(folder.glob('*.ini'))
    if len(found) > 1:
        raise SystemExit(f'several protocols in {folder}, choose one with --protocol: '
                         + ', '.join(p.name for p in found))
    return found[0] if found else folder / '*.ini'


def data_hint(data, with_eeg):
    lines = ['Expected layout of the data folder (as in the demo data):',
             f'  {data / "fmri"}: ' + ', '.join(sub + '/' for sub in FMRI_SUBDIRS)]
    if with_eeg:
        lines.append(f'  {data / "eeg"}: the BrainVision recording (.vhdr with its .eeg/.dat and .vmrk files)')
        lines.append('Alternatively set paths.eeg_file to null in config.yaml to use the built-in NFB generator.')
    return '\n'.join(lines)


def check_data(data, protocol_ini, eeg_file, watch):
    problems = []
    if eeg_file is not None and not eeg_file.exists():
        problems.append(f'EEG file not found: {eeg_file}')
    fmri = data / 'fmri'
    if not fmri.is_dir():
        problems.append(f'fMRI data folder not found: {fmri}')
    else:
        missing = [sub for sub in FMRI_SUBDIRS if not (fmri / sub).is_dir()]
        if missing:
            problems.append(f'{fmri} is missing subfolders {missing}')
    if not protocol_ini.is_file():
        problems.append(f'protocol ini file not found: {protocol_ini}')
    if watch is not None and not watch.is_dir():
        problems.append(f'watch folder (paths.watch) not found: {watch}')
    if problems:
        hint = data_hint(data, eeg_file is not None)
        raise SystemExit('missing input data:\n' + '\n'.join(f'- {p}' for p in problems) + '\n\n' + hint)


def clear_sim_watch(watch, dicom):
    copies = {path.name for path in dicom.iterdir()}
    if watch.is_dir():
        for path in watch.iterdir():
            if path.is_file() and path.name in copies:
                path.unlink()
        if not any(watch.iterdir()):
            watch.rmdir()
    shutil.rmtree(watch.parent / f'.{watch.name}_staging', ignore_errors=True)


def tidy(run_dir, watch_sim, dicom):
    results = run_dir / 'eeg' / 'results'
    for path in results.glob('*/*'):
        if not (run_dir / 'eeg' / path.name).exists():
            shutil.move(str(path), str(run_dir / 'eeg' / path.name))
    for folder in (*results.glob('*'), results):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    if watch_sim is not None:
        clear_sim_watch(watch_sim, dicom)


def check_server(server_dir):
    if not (server_dir / 'main.py').is_file():
        raise SystemExit(f'prediction server not found: {server_dir} (expected main.py inside)')


def write_nfb_config(src, dst, eeg_file, stream):
    tree = ET.parse(src)
    root = tree.getroot()
    if eeg_file is not None:
        root.find('sInletType').text = 'lsl_from_file'
        root.find('sRawDataFilePath').text = str(eeg_file)
    else:
        root.find('sInletType').text = 'lsl_generator'
        root.find('sRawDataFilePath').text = ''
    root.find('sOutletStreamName').text = stream
    tree.write(dst, encoding='utf-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description='run NFB + pyOpenNFT (EEG-fMRI neurofeedback chain)')
    parser.add_argument('data', type=Path, nargs='?',
                        help='data folder with fmri/ and eeg/ inside, default is paths.data of the config')
    parser.add_argument('--config', type=Path, default=HERE / 'config.yaml')
    parser.add_argument('--mode', choices=('online', 'offline'), help='mode, default is taken from the config')
    parser.add_argument('--protocol', type=Path,
                        help='protocol .ini, relative to the data folder or a file name in <data>/fmri/protocols; '
                             'default is the only .ini in <data>/fmri/protocols')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    mode = args.mode or cfg.mode
    online = mode == 'online'
    if args.data:
        data = args.data.expanduser().resolve()
    elif cfg.paths.get('data'):
        data = resolve(cfg.paths.data)
    else:
        raise SystemExit('no data folder: give it on the command line (python launcher/run.py /path/to/data) '
                         'or set paths.data in the config')
    # input paths are relative to the data folder
    protocol_ini = find_protocol(data, args.protocol)
    eeg_file = resolve(cfg.paths.eeg_file, data) if cfg.paths.eeg_file else None
    # a real scanner exports into paths.watch, otherwise the simulator fills <data>/fmri/watch
    scanner_watch = resolve(cfg.paths.watch) if online and cfg.paths.get('watch') else None
    out_root = resolve(cfg.paths.output) if cfg.paths.get('output') else data / 'output'
    server_repo = resolve(cfg.paths.server_repo) if cfg.paths.server_repo else None
    server_host = cfg.server.get('host', '127.0.0.1')
    server_port = cfg.server.port
    check_host = '127.0.0.1' if server_host in ('0.0.0.0', '') else server_host

    if eeg_file is None:
        log('EEG source: built-in NFB generator (paths.eeg_file is not set)')
    else:
        log(f'EEG source: {eeg_file}')

    check_data(data, protocol_ini, eeg_file, scanner_watch)
    if server_repo:
        check_server(server_repo)
    check_nothing_running(cfg.nfb_stream, check_host, server_port, server_repo is not None)

    dicom = data / 'fmri' / 'dicom'
    watch_sim = None
    if not online:
        watch = dicom
    elif scanner_watch is not None:
        watch = scanner_watch
        log(f'watch folder: {watch} (scanner simulator is off)')
    else:
        watch = watch_sim = data / 'fmri' / 'watch'
        clear_sim_watch(watch, dicom)        # copies left by an interrupted run
        if watch.exists():
            raise SystemExit(f'{watch} holds files that are not volumes from {dicom}, move them away')
        watch.mkdir()
        log(f'watch folder: {watch} (the scanner simulator copies {dicom.name}/ here, one volume per TR)')

    run_dir = out_root / f'{time.strftime("%Y-%m-%d_%H-%M-%S")}_{mode}'
    for sub in ('fmri', 'eeg'):
        (run_dir / sub).mkdir(parents=True)
    log(f'run folder: {run_dir}')

    run_ini = run_dir / 'run.ini'
    ini = make_ini.read_ini(protocol_ini)
    make_ini.rewrite(ini, data / 'fmri', run_dir / 'fmri', watch, online)
    with open(run_ini, 'w', encoding='utf-8') as f:
        ini.write(f, space_around_delimiters=False)

    nfb_xml = run_dir / 'nfb.xml'
    write_nfb_config(resolve(cfg.nfb_config), nfb_xml, eeg_file, cfg.nfb_stream)

    children = Children()
    failed = False
    try:
        procs = []
        if server_repo:
            procs.append(('server', children.start(
                'server', [PY, '-m', 'uvicorn', 'main:app', '--host', server_host, '--port', server_port],
                cwd=server_repo)))
        # use pynfb from the nfb/ submodule
        nfb_env = {'PYTHONPATH': str(PROJECT_ROOT / 'nfb') + os.pathsep + os.environ.get('PYTHONPATH', '')}
        procs.append(('nfb', children.start(
            'nfb', [PY, '-m', 'pynfb.main', '-x', nfb_xml], cwd=run_dir / 'eeg', extra_env=nfb_env)))
        wait_for(lambda: stream_exists(cfg.nfb_stream), cfg.startup_timeout, f'LSL stream {cfg.nfb_stream}', procs)
        if server_repo:
            wait_for(lambda: prediction_ready(check_host, server_port), cfg.startup_timeout, 'predictions', procs)

        core_watching = threading.Event()

        def on_gui_line(line):
            if 'calc process started' in line:
                core_watching.set()

        gui_cmd = [PY, HERE / 'gui_autostart.py', '--ini', run_ini]
        if cfg.gui.autostart:
            gui_cmd.append('--autostart')
            if cfg.gui.autoclose:
                gui_cmd.append('--autoclose')
        gui = children.start('pyOpenNFT', gui_cmd, cwd=run_dir / 'fmri', on_line=on_gui_line)

        if online:
            log('waiting for pyOpenNFT to start')
            while not core_watching.wait(1):
                if gui.poll() is not None:
                    raise SystemExit(f'pyOpenNFT closed before start (code {gui.returncode})')
            if watch_sim is not None:
                time.sleep(2)
                children.start('scanner', [PY, HERE / 'scanner_sim.py', '--ini', run_ini,
                                           '--src', dicom,
                                           '--log', run_dir / 'fmri' / 'scanner_sim_log.csv'], cwd=run_dir)

        gui.wait()
        log(f'pyOpenNFT closed (code {gui.returncode})')
        failed = gui.returncode != 0
    except KeyboardInterrupt:
        log('interrupted')
    finally:
        children.stop_all()
        tidy(run_dir, watch_sim, dicom)
        log(f'run folder: {run_dir}')
    if failed:
        raise SystemExit('pyOpenNFT exited with an error, see its messages above')


if __name__ == '__main__':
    main()
