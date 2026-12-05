# a notebook's progress, results and errors written to files, so a run on another computer can be followed from this one
# (the notebook's own output only reaches the disk when it is saved). Keep the folder on shared storage, not /tmp.
import hashlib
import json
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

# settings that don't change what a run learns, so they don't change its name: where things are, how fast data loads,
# and when to stop (patience can be raised to let a run go on)
FREE_SETTINGS = ("checkpoint_dir", "name", "data_dir", "num_workers", "patience", "min_delta", "save_every")


def named_run(config, prefix: str, train_ids=None, val_ids=None, root: str | Path = "checkpoints"):
    """`config` (a `TrainConfig` or `DiseaseTrainConfig`) with its own folder and file names, so runs never overwrite or
    continue each other: `<root>/<name>/<name>_best.pt`, `..._log.csv`, ..., where name = `prefix` (e.g. with the lr in
    words) + 6 characters from a hash of all its settings and of its training and validation x-rays.

    Change any setting (lr, batch size, ...) or the x-rays (e.g. TRAIN_FRAC) and the name changes: a new run in a new
    folder. The same settings and x-rays give the same name again, so running again continues or loads that run.
    `FREE_SETTINGS` don't count."""
    settings = {k: v for k, v in asdict(config).items() if k not in FREE_SETTINGS}
    ids = [None if i is None else sorted(map(str, i)) for i in (train_ids, val_ids)]
    digest = hashlib.sha1(json.dumps([settings, ids], sort_keys=True, default=str).encode()).hexdigest()[:6]
    name = f"{prefix}_{digest}"
    return replace(config, checkpoint_dir=str(Path(root) / name), name=name)


class RunLog:
    """Everything goes to `folder`: `run.log` (one timestamped line per message, and the traceback of any error raised in
    the notebook) and one CSV per result table.

        log = RunLog("results/cluster_infiltration_unsupervised")
        log("k-means done")                  # printed and added to run.log
        log.table(df, "kmeans")              # results/cluster_infiltration_unsupervised/kmeans.csv
    """

    def __init__(self, folder: str | Path, catch_errors: bool = True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file = self.folder / "run.log"
        if catch_errors:
            self._catch_errors()

    def __call__(self, *message, show: bool = True) -> None:
        text = " ".join(str(m) for m in message)
        if show:
            print(text)
        with open(self.file, "a") as f:
            for line in text.splitlines() or [""]:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")

    def table(self, df: pd.DataFrame, name: str) -> Path:
        """Save `df` as `<folder>/<name>.csv` and note it in run.log."""
        path = self.folder / f"{name}.csv"
        df.to_csv(path)
        self(f"saved {path}", show=False)
        return path

    def _catch_errors(self) -> None:
        """In IPython (a notebook): also write the traceback of every error to run.log, then show it as usual."""
        try:
            ip = get_ipython()  # noqa: F821, only defined in IPython
        except NameError:
            return

        def handler(shell, etype, value, tb, tb_offset=None):
            self("ERROR\n" + "".join(traceback.format_exception(etype, value, tb)).rstrip(), show=False)
            shell.showtraceback((etype, value, tb), tb_offset=tb_offset)

        ip.set_custom_exc((BaseException,), handler)
