import signal, socket, subprocess, os, argparse, sys, threading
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

# expected data layout, see data/README.md
DATA_SUBDIRS = ('dicom', 'rois', 'protocols', 'structural', 'epi_template')


def log(msg):
    print(f'[run] {msg}', flush=True)


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else HERE / path).resolve()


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
        # SIGTERM to the whole group first; escalate to SIGKILL after 5 s so
        # a child that ignores SIGTERM cannot hold the port
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(5)
            return
        except subprocess.TimeoutExpired:
            log(f'{name}: did not exit after SIGTERM, killing')
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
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
            if s.connect_ex((host, port)) == 0:
                raise SystemExit(f'port {port} is busy: the prediction server is already running')
    for name in ('EEG_raw', stream):
        if stream_exists(name):
            raise SystemExit(f'LSL stream {name} already exists: NFB is already running')


def data_hint(data_dir, with_eeg):
    lines = []
    subs = ', '.join(str(data_dir / sub) for sub in DATA_SUBDIRS)
    lines.append(f'Expected layout (see data/README.md in the repository root):')
    lines.append(f'  {subs}')
    if with_eeg:
        eeg_dir = data_dir.parent / 'eeg'
        lines.append(f'  {eeg_dir / "recording.vhdr"} (with .eeg and .vmrk files)')
        lines.append('Alternatively set paths.eeg_file to null in config.yaml to use the built-in NFB generator.')
    return '\n'.join(lines)


def check_data(cfg, data, eeg_file, mode):
    problems = []
    if eeg_file is not None and not eeg_file.exists():
        problems.append(f'EEG file not found: {eeg_file}\n'
                        f'  Place the BrainVision recording (recording.vhdr with .eeg and .vmrk)\n'
                        f'  into {eeg_file.parent}.')
    if not data.exists():
        problems.append(f'MRI data folder not found: {data}')
    else:
        missing = [sub for sub in DATA_SUBDIRS if not (data / sub).is_dir()]
        if missing:
            problems.append(f'MRI data folder is missing subfolders {missing} in {data}')
    protocol_ini = resolve(cfg.protocol_ini[mode])
    if not protocol_ini.is_file():
        problems.append(f'protocol ini file not found: {protocol_ini}')
    if problems:
        hint = data_hint(data, eeg_file is not None)
        raise SystemExit('missing input data:\n' + '\n'.join(f'- {p}' for p in problems) + '\n\n' + hint)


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
    parser.add_argument('--config', type=Path, default=HERE / 'config.yaml')
    parser.add_argument('--mode', choices=('online', 'offline'), help='mode, default is taken from the config')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    mode = args.mode or cfg.mode
    online = mode == 'online'
    data = resolve(cfg.paths.data)
    out = resolve(cfg.paths.output)
    eeg_file = resolve(cfg.paths.eeg_file) if cfg.paths.eeg_file else None
    server_repo = resolve(cfg.paths.server_repo) if cfg.paths.server_repo else None
    server_host = cfg.server.get('host', '127.0.0.1')
    server_port = cfg.server.port
    # a bind-all address is checked locally
    check_host = '127.0.0.1' if server_host in ('0.0.0.0', '') else server_host
    out.mkdir(parents=True, exist_ok=True)

    if eeg_file is None:
        log('EEG source: built-in NFB generator (paths.eeg_file is not set)')
    else:
        log(f'EEG source: {eeg_file}')

    check_data(cfg, data, eeg_file, mode)
    if server_repo:
        check_server(server_repo)

    run_ini = out / f'run_{mode}.ini'
    ini = make_ini.read_ini(resolve(cfg.protocol_ini[mode]))
    ini_paths = make_ini.rewrite(ini, data, out, online)
    for key in ('WatchFolder', 'WorkFolder'):
        ini_paths[key].mkdir(parents=True, exist_ok=True)
    with open(run_ini, 'w', encoding='utf-8') as f:
        ini.write(f, space_around_delimiters=False)
    log(f'ini: {run_ini}')

    nfb_xml = out / 'nfb_run.xml'
    write_nfb_config(resolve(cfg.nfb_config), nfb_xml, eeg_file, cfg.nfb_stream)

    check_nothing_running(cfg.nfb_stream, check_host, server_port, server_repo is not None)

    children = Children()
    try:
        procs = []
        if server_repo:
            procs.append(('server', children.start(
                'server', [PY, '-m', 'uvicorn', 'main:app', '--host', server_host, '--port', server_port],
                cwd=server_repo)))
        # make sure pynfb is imported from this project's nfb/ folder
        nfb_env = {'PYTHONPATH': str(PROJECT_ROOT / 'nfb') + os.pathsep + os.environ.get('PYTHONPATH', '')}
        procs.append(('nfb', children.start(
            'nfb', [PY, '-m', 'pynfb.main', '-x', nfb_xml], cwd=out, extra_env=nfb_env)))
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
        gui = children.start('pyOpenNFT', gui_cmd, cwd=out, on_line=on_gui_line)

        if online:
            log('waiting for pyOpenNFT to start')
            while not core_watching.wait(1):
                if gui.poll() is not None:
                    raise SystemExit(f'pyOpenNFT closed before start (code {gui.returncode})')
            time.sleep(2)
            children.start('scanner', [PY, HERE / 'scanner_sim.py', '--ini', run_ini,
                                       '--src', data / 'dicom', '--clean'], cwd=out)

        gui.wait()
        log(f'pyOpenNFT closed (code {gui.returncode})')
    except KeyboardInterrupt:
        log('interrupted')
    finally:
        children.stop_all()


if __name__ == '__main__':
    main()
