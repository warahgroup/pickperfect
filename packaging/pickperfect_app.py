"""PyInstaller entry point for the PickPerfect desktop app."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from pickperfect.app.main import main

    raise SystemExit(main())
