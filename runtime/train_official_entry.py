#!/usr/bin/env python3
"""Thin launcher for official train.train on Android proot.

Why this exists:
Official train/train.py hardcodes DataLoader(num_workers=4, persistent_workers=True,
prefetch_factor=8, pin_memory=True). On Android proot, multiprocessing SemLock
(POSIX named semaphores via sem_open in /dev/shm) raises PermissionError(EACCES)
and aborts training before step 1.

This entry ONLY adjusts DataLoader construction kwargs (num_workers defaults to 0
so batches are loaded in the main process without multiprocessing SemLock queues;
pin_memory=False since training is pure CPU). All official training code, model
forward/backward, loss, optimizer, LR schedule, checkpoint pairing/resume and
savee() small-weight export remain 100% official train/train.py unchanged.

Usage: identical arguments to `python -m train.train`, plus optional
`--dataloader-workers N` (default 0).
"""
import os
import runpy
import sys


def main():
    argv = list(sys.argv[1:])
    dl_workers = 0
    if "--dataloader-workers" in argv:
        i = argv.index("--dataloader-workers")
        if i + 1 >= len(argv):
            raise SystemExit("--dataloader-workers 需要一个整数参数")
        dl_workers = max(0, int(argv[i + 1]))
        del argv[i:i + 2]

    import torch.utils.data as tud
    orig_dl = tud.DataLoader
    printed = {"done": False}

    def data_loader_factory(*args, **kwargs):
        nw = max(0, int(dl_workers))
        kwargs["num_workers"] = nw
        # CPU-only training: avoid pin_memory thread queues & unnecessary pinned RAM.
        kwargs["pin_memory"] = False
        if nw <= 0:
            kwargs["persistent_workers"] = False
            kwargs.pop("prefetch_factor", None)
        else:
            kwargs["persistent_workers"] = True
            if kwargs.get("prefetch_factor") is None:
                kwargs["prefetch_factor"] = 2
        if not printed["done"]:
            printed["done"] = True
            print(
                f"[训练适配] 官方 DataLoader 已按手机 proot 适配：num_workers={nw}"
                f"（{'主进程直接读取，不创建 multiprocessing SemLock 队列' if nw == 0 else '多进程预取'}），"
                f"persistent_workers={kwargs['persistent_workers']}，pin_memory=False；官方训练主逻辑不变。",
                flush=True,
            )
        return orig_dl(*args, **kwargs)

    tud.DataLoader = data_loader_factory
    rvc_root = os.environ.get("RVC_OFFICIAL_ROOT", "/opt/rvc/RVC")
    if rvc_root not in sys.path:
        sys.path.insert(0, rvc_root)
    os.chdir(rvc_root)
    sys.argv = [os.path.join(rvc_root, "train/train.py")] + argv
    runpy.run_module("train.train", run_name="__main__")


if __name__ == "__main__":
    main()
