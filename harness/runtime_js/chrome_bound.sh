#!/bin/sh
# Headless Chrome bound to the node process that launches it (gpu_launch.cjs, 2026-10-31).
#
# puppeteer starts Chrome detached, in a process group of its own, and kills it from a node 'exit'
# handler.  A SIGKILLed node (every harness timeout is a killpg(SIGKILL) of the node's group, which is
# not Chrome's) never runs that handler, so the browser lived on with nobody to close it, and under
# load those strays piled up until a shared server ran out of memory (2026-10-28).  `setpriv --pdeathsig KILL`
# makes the kernel kill Chrome the moment its parent dies; exec keeps the PID puppeteer tracks.
# $C3D_CHROME_BIN is the real binary (puppeteer.executablePath()), set by gpu_launch.cjs.
exec setpriv --pdeathsig KILL -- "$C3D_CHROME_BIN" "$@"
