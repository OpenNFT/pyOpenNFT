import argparse
import multiprocessing as mp
import signal
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[0:0] = [str(REPO), str(REPO / 'projects')]


def main():
    parser = argparse.ArgumentParser(description='pyOpenNFT with a prepared ini file')
    parser.add_argument('--ini', type=Path, required=True)
    parser.add_argument('--autostart', action='store_true', help='run Setup + Start automatically')
    parser.add_argument('--autoclose', action='store_true', help='close after the run is finished')
    args = parser.parse_args()

    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    import opennft_gui_proj as gui
    from opennft import config, setting_utils

    mp.set_start_method('spawn')
    app = QApplication(sys.argv[:1])
    app.setApplicationName(config.APP_NAME)
    app.setOrganizationName(config.APP_NAME)
    config.MATLAB_NAME_SUFFIX = '_{}'.format(setting_utils.generate_random_number_string())

    w = gui.OpenNFTManager()
    w.choose_set_file(str(args.ini.resolve()))

    # close the window on SIGTERM/SIGINT
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: w.close())
    wake = QTimer(w)
    wake.timeout.connect(lambda: None)
    wake.start(200)
    if args.autostart:
        def close_when_done():
            if w.exchange_data is not None and w.exchange_data['is_stopped']:
                done_timer.stop()
                w.close()

        done_timer = QTimer(w)
        done_timer.timeout.connect(close_when_done)

        def setup_and_start():
            try:
                w.setup()
                w.start()
            except Exception:
                traceback.print_exc()
                app.exit(1)
                return
            if args.autoclose:
                done_timer.start(500)
        QTimer.singleShot(1000, setup_and_start)
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
